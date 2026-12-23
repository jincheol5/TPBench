import torch

class Sampler:
    @staticmethod
    def random_TR_sampling(
            n_sample:int,
            query_time:int,
            event_src:torch.Tensor,
            event_dst:torch.Tensor,
            event_t:torch.Tensor,
            TR_label:torch.Tensor,
            previous_nodes:torch.Tensor|None=None,
            generator:torch.Generator|None=None,
        ):
        """
        Observed Node 기반의 Uniform TR Sampling
        - 현재까지 한 번이라도 interaction에 참여한 노드만 후보로 설정
        - Positive와 Negative를 각각 최대 n_sample개씩 비복원 추출
        - 후보가 부족하면 두 클래스 모두 더 적은 후보 수에 맞춰 추출
        - 중복 pair 비허용
        - self pair 비허용

        previous_nodes에는 전달한 이벤트 이전까지 관측한 노드를 지정한다.

        Return:
            src: [2*n_sample,], long
            dst: [2*n_sample,], long
            query_t: [2*n_sample,], long
            label: [2*n_sample,], float32
            pos_mask: [2*n_sample,], bool
        """
        seen=event_t<=query_time
        nodes=torch.cat((event_src[seen],event_dst[seen]))
        if previous_nodes is not None:
            nodes=torch.cat((previous_nodes,nodes))
        nodes=nodes.unique()
        nodes=nodes[nodes!=0]
        reachable=TR_label[nodes[:,None],nodes].bool()
        reachable.fill_diagonal_(False)
        n_pos=int(reachable.sum().item())
        n_neg=nodes.numel()*(nodes.numel()-1)-n_pos
        count=min(n_sample,n_pos,n_neg)
        pairs=nodes.new_empty((2*count,2))
        if count:
            for start in (0,count):
                candidates=reachable.nonzero(as_tuple=False)
                indices=torch.randperm(len(candidates),generator=generator)[:count]
                pairs[start:start+count]=nodes[candidates[indices]]
                if start==0:
                    reachable.logical_not_().fill_diagonal_(False)

        order=torch.randperm(2*count,generator=generator)
        pairs=pairs[order]
        pos_mask=order<count
        return {
            "src":pairs[:,0],
            "dst":pairs[:,1],
            "query_t":torch.full_like(order,query_time),
            "label":pos_mask.float(),
            "pos_mask":pos_mask,
        }

    @staticmethod
    def multi_hop_sampling(
            n_sample:int,
            TR_label:torch.Tensor,
            TR_hop:torch.Tensor,
            query_time:int=0
        ):
        """
        도달 가능한 노드 쌍을 hop 구간별로 최대 n_sample개씩 반환한다.

        1 hop
        2 ~ 5 hop
        6 ~ 10 hop
        11 ~ hop

        비복원 추출하며, 후보가 없는 구간은 각 필드에 빈 텐서를 반환한다.
        """
        reachable=TR_label.bool()
        samples={}
        for name,lower,upper in (
                ("1hop",1,2),
                ("2-5hop",2,6),
                ("6-10hop",6,11),
                ("11+hop",11,None),
            ):
                mask=reachable & (TR_hop>=lower)
                if upper is not None:
                    mask &= TR_hop<upper
                pairs=Sampler._sample_pairs(mask,n_sample,name,fill_shortfall=False)
                src,dst=pairs.unbind(dim=1)
                samples[name]={
                    "src":src,
                    "dst":dst,
                    "query_t":torch.full_like(src,query_time),
                    "hop":TR_hop[src,dst],
                    "label":torch.ones_like(src,dtype=torch.float32),
                    "pos_mask":torch.ones_like(src,dtype=torch.bool),
                }
        return samples

    @staticmethod
    def _sample_pairs(mask:torch.Tensor, n_sample:int, name:str, *, fill_shortfall:bool=True):
        """
        0번 노드와 self pair를 제외하고 fill_shortfall이 참이면 부족한 수만큼 복원 추출한다.
        """
        if n_sample==0:
            return torch.empty((0,2),dtype=torch.long,device=mask.device)
        valid=mask[1:,1:].clone()
        valid.fill_diagonal_(False)
        candidates=valid.nonzero(as_tuple=False)
        count=len(candidates)
        if not fill_shortfall:
            n_sample=min(n_sample,count)
        if count==0:
            return candidates
        indices=torch.randperm(count,device=mask.device)[:n_sample]
        if count<n_sample:
            extra=torch.randint(count,(n_sample-count,),device=mask.device)
            indices=torch.cat((indices,extra))
        return candidates[indices]+1

    @staticmethod
    def _shuffle_pairs(positive:torch.Tensor, negative:torch.Tensor, query_time:int, *, paired=False):
        pairs=torch.cat((positive,negative))
        order=torch.randperm(len(pairs),device=pairs.device)
        pairs=pairs[order]
        pos_mask=order<len(positive)
        sample={
            "src":pairs[:,0],
            "dst":pairs[:,1],
            "query_t":torch.full_like(order,query_time),
            "label":pos_mask.float(),
            "pos_mask":pos_mask,
        }
        if paired:
            # Both halves have the same pair order before shuffling.
            sample["pair_id"]=torch.arange(len(positive),device=pairs.device).repeat(2)[order]
        return sample

    @staticmethod
    def temporal_ordering_sampling(
            n_sample:int,
            TR_label:torch.Tensor,
            SR_label:torch.Tensor,
            query_time:int=0
        ):
        """
        같은 시점의 정적 경로가 있는 노드 쌍에서 각 클래스별 n_sample개 추출.
        양성은 시간 순서를 지키는 경로가 있고, 음성은 정적 경로만 있다.
        """
        if TR_label.shape!=SR_label.shape:
            raise ValueError("TR_label and SR_label must have the same shape")
        temporal=TR_label.bool()
        static=SR_label.bool()
        positive=Sampler._sample_pairs(static & temporal,n_sample,"positive")
        negative=Sampler._sample_pairs(static & ~temporal,n_sample,"negative")
        # Skip batches without a valid comparison.
        count=min(len(positive),len(negative))
        return Sampler._shuffle_pairs(positive[:count],negative[:count],query_time)

    @staticmethod
    def temporal_directionality_sampling(
            n_sample:int,
            TR_label:torch.Tensor,
            query_time:int=0
        ):
        """
        한 방향으로만 시간 경로가 있는 노드 쌍을 n_sample개 추출.
        도달 가능한 방향을 양성으로, 같은 쌍의 역방향을 음성으로 사용한다.
        """
        temporal=TR_label.bool()
        positive=Sampler._sample_pairs(temporal & ~temporal.T,n_sample,"one-way")
        return Sampler._shuffle_pairs(positive,positive.flip(1),query_time,paired=True)
