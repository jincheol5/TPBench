import unittest

import torch
from torch.utils.data import DataLoader,TensorDataset

from utils import TrainUtils


class SamplingGeneratorTest(unittest.TestCase):
    def test_epoch_sampling_is_independent_of_model_rng(self):
        nodes=torch.arange(1,9).repeat(2)
        events=TensorDataset(nodes,nodes.roll(1),torch.arange(16),torch.arange(16))
        loader=DataLoader(events,batch_size=8,shuffle=False)
        labels=torch.ones(2,9,9,dtype=torch.bool).triu(1)

        def draw(seed,epoch):
            batches=TrainUtils.get_TR_sample_loader(
                graph_loader=loader,n_sample=6,n_pair=5,candidates=nodes.tolist(),
                TR_label=labels,generator=TrainUtils.sampling_generator(seed,epoch)
            )
            return [{k:v.tolist() for k,v in batch.items()} for batch in batches]

        with torch.random.fork_rng(devices=[]):
            reference=draw(1,0)
            torch.rand(500)
            self.assertEqual(reference,draw(1,0))
            self.assertNotEqual(reference,draw(1,1))
            self.assertNotEqual(reference,draw(2,0))
