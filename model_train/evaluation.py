"""Shared test evaluation for batch-end temporal reachability."""
import torch
from tqdm import tqdm

from model import BP_MoE,CTAN,ReaCH_TGN,TGN,TPNet
from utils import MetricUtils

HOP_METRICS={
    "1hop":"recall_1",
    "2-5hop":"recall_2_5",
    "6-10hop":"recall_6_10",
    "11+hop":"recall_11_plus",
}
TEST_METRICS=("acc","ap","auc",*HOP_METRICS.values(),"to_auc","td_pairwise_acc")


def direction_scores(logits,sample):
    """Match opposite directions within this batch, including repeated pairs."""
    ids=sample["pair_id"]
    pos=sample["pos_mask"]
    forward=logits[pos][ids[pos].argsort()]
    reverse=logits[~pos][ids[~pos].argsort()]
    return (forward>reverse).float()+0.5*(forward==reverse).float()


def _predict_batch(model,events,groups,device):
    src,dst,t,edge=(tensor.to(device) for tensor in events)
    model.graph.update_in_adj(src=src,dst=dst,event_t=t,edge=edge)
    if isinstance(model,(TGN,ReaCH_TGN,BP_MoE)):
        model.update_memory(src=src,dst=dst,event_t=t,edge=edge)
    elif isinstance(model,TPNet):
        model.nrm.random_ft_propagation(src=src,dst=dst,event_t=t)

    if isinstance(model,CTAN):
        # Propagate the union of all query nodes before updating event memory.
        query_src=torch.cat([s["src"] for s in groups.values()]).to(device)
        query_dst=torch.cat([s["dst"] for s in groups.values()]).to(device)
        state=model.propagate(src,dst,t,query_src,query_dst)
        model.update_memory(src,dst,t,state["propagated_node"],state["final_state"])
        scores=model(state["sample_src_state"],state["sample_dst_state"]).cpu()
        lengths=[len(s["src"]) for s in groups.values()]
        return dict(zip(groups,scores.split(lengths)))

    # Bound peak memory for recursive neighborhood encoders.
    scores={}
    for name,sample in groups.items():
        if not sample["src"].numel():
            scores[name]=torch.empty(0)
            continue
        scores[name]=model(
            src=sample["src"].to(device),
            dst=sample["dst"].to(device),
            event_t=sample["query_t"].to(device)
        ).reshape(-1).cpu()
    return scores


class ReachabilityEvaluator:
    @staticmethod
    @torch.no_grad()
    def test(model,test_loader,test_sample_loader,**kwargs):
        if not len(test_loader) or len(test_loader)!=len(test_sample_loader):
            raise ValueError("Expected one sample bundle per nonempty test batch")
        if "multi_hop" not in test_sample_loader[0]:
            raise ValueError("Regenerate test samples with app.dataset.save_sample_loader --purpose test")
        device=torch.device("cuda" if torch.cuda.is_available() else
                            "mps" if torch.backends.mps.is_available() else "cpu")
        model.to(device)
        model.graph.to_device(device=device)
        model.eval()
        predictions={key:[] for key in ("random","ordering","directionality",*HOP_METRICS)}
        labels={"random":[],"ordering":[]}
        for events,bundle in tqdm(zip(test_loader,test_sample_loader),total=len(test_loader),desc="Test"):
            groups={
                "random":bundle["random"],
                **bundle["multi_hop"],
                "ordering":bundle["ordering"],
                "directionality":bundle["directionality"],
            }
            scores=_predict_batch(model,events,groups,device)
            scores["directionality"]=direction_scores(scores["directionality"],groups["directionality"])
            for key in predictions:
                predictions[key].append(scores[key])
            for key in labels:
                labels[key].append(groups[key]["label"])

        # Pool examples across batches. An entirely empty stratum has undefined mean.
        logits={key:torch.cat(values) for key,values in predictions.items()}
        random=logits["random"]
        target=torch.cat(labels["random"])
        ordering=torch.cat(labels["ordering"])
        return {
            "acc":MetricUtils.compute_ACC(random,target) if target.numel() else float("nan"),
            "ap":MetricUtils.compute_AP(random,target) if target.numel() else float("nan"),
            "auc":MetricUtils.compute_AUC(random,target) if target.numel() else float("nan"),
            **{metric:(logits[key]>=0).float().mean().item() for key,metric in HOP_METRICS.items()},
            "to_auc":MetricUtils.compute_AUC(logits["ordering"],ordering) if ordering.numel() else float("nan"),
            "td_pairwise_acc":logits["directionality"].mean().item(),
        }
