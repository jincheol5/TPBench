import math
import unittest
from unittest.mock import Mock,patch

import pandas as pd
import torch

from app.dataset import save_SR_result,save_TR_result,save_sample_loader
from model_train.evaluation import TEST_METRICS,ReachabilityEvaluator,direction_scores
from utils import DataUtils,Sampler


class EvaluationTest(unittest.TestCase):
    def test_direction_matching(self):
        sample={"pair_id":torch.tensor([1,0,2,2,1,0]),
                "pos_mask":torch.tensor([True,False,False,True,False,True])}
        logits=torch.tensor([2.,1.,4.,4.,3.,2.])
        torch.testing.assert_close(direction_scores(logits,sample),torch.tensor([1.,0.,0.5]))

    def test_pooled_recall_and_empty_groups(self):
        model=Mock()
        model.side_effect=lambda src,dst,event_t: (src-dst).float()
        batches=[]
        events=[]
        for src,dst in [([2],[1]),([1,1,1],[2,3,4])]:
            h=torch.zeros(5,5,dtype=torch.long)
            h[src,dst]=1
            y=h.bool()
            nodes=torch.arange(1,5)
            t=torch.ones_like(nodes)
            events.append((nodes,nodes,t,t))
            batches.append({
                "random":Sampler.random_TR_sampling(2,1,nodes,nodes,t,y),
                "multi_hop":Sampler.multi_hop_sampling(10,y,h,1),
                "ordering":Sampler.temporal_ordering_sampling(2,y,y,1),
                "directionality":Sampler.temporal_directionality_sampling(2,y,1),
            })
        model.to.return_value=model
        result=ReachabilityEvaluator.test(model,events,batches)
        self.assertEqual(tuple(result),TEST_METRICS)
        self.assertEqual(model.graph.update_in_adj.call_count,2)
        self.assertEqual(result["recall_1"],0.25)
        self.assertEqual(result["td_pairwise_acc"],0.5)
        self.assertTrue(math.isnan(result["recall_11_plus"]))
        self.assertTrue(math.isnan(result["to_auc"]))

    def test_saved_splits(self):
        import tempfile
        df=pd.DataFrame(dict(u=range(1,21),i=range(2,22),idx=range(1,21),t=range(1,21)))
        config=dict(dataset_name="CollegeMsg",batch_size=2)
        with tempfile.TemporaryDirectory() as root,patch("utils.data_utils.BASE_PATH",root), \
                patch.object(DataUtils,"preprocess_SNAP_dataset",return_value={"graph_df":df}):
            save_TR_result.main(**config)
            save_SR_result.main(**config)
            for purpose in ("val","test"):
                args=dict(**config,purpose=purpose,seed=1)
                save_sample_loader.main(**args)
                samples=DataUtils.load_sample_loader(**args)
                if purpose=="val":
                    self.assertIn("src",samples[0])
                    self.assertNotIn("multi_hop",samples[0])
                else:
                    self.assertEqual(set(samples[0]),{"random","multi_hop","ordering","directionality"})
                    self.assertGreater(len(samples[0]["multi_hop"]["11+hop"]["src"]),0)
                    sample=samples[0]["directionality"]
                    self.assertTrue((direction_scores(sample["label"],sample)==1).all())
