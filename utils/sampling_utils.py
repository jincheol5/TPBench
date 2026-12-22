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
        ):
        """
        Observed Node 기반의 Uniform TR Sampling
        - 현재까지 한 번이라도 interaction에 참여한 노드만 후보로 설정
        - Positive와 Negative를 각각 최대 n_sample개씩 비복원 추출
        - 후보가 부족하면 두 클래스 모두 더 적은 후보 수에 맞춰 추출
        - 중복 pair 비허용
        - self pair 비허용

        event_src, event_dst, event_t는 이전 배치를 포함한 누적 이벤트 이력을 전달해야 한다.

        Return:
            src: [2*n_sample,], long
            dst: [2*n_sample,], long
            query_t: [2*n_sample,], long
            label: [2*n_sample,], float32
            pos_mask: [2*n_sample,], bool
        """
        seen=event_t<=query_time
        nodes=torch.cat((event_src[seen],event_dst[seen])).unique()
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
                indices=torch.randperm(len(candidates))[:count]
                pairs[start:start+count]=nodes[candidates[indices]]
                if start==0:
                    reachable.logical_not_().fill_diagonal_(False)

        order=torch.randperm(2*count)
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
            TR_label:torch.Tensor,
            TR_hop:torch.Tensor
        ):
        """
        """

    @staticmethod
    def temporal_ordering_sampling(
            n_sample:int,
            TR_label:torch.Tensor
        ):
        """
        두 노드 a, b에서 a에서 b로의 static path는 존재하지만 temporal path는 존재하지 않는 노드 쌍 sampling
        positive pair: static path 존재

        """

    @staticmethod
    def temporal_directionality_sampling(
            n_sample:int,
            TR_label:torch.Tensor
        ):
        """
        """
    