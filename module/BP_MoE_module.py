"""Behavior-pattern experts and noisy routing (Chen et al., KBS 2024)."""
import torch
from torch import nn
from torch.nn import functional as F

from .common.mixer_module import GraphMixer_MLPMixerBlock
from .common.mlp_module import MLP

class SpatialExpert(nn.Module):
    def __init__(self,dim,edge_dim,time_dim,heads):
        super().__init__()
        self.query=nn.Linear(dim+time_dim,dim)
        self.context=nn.Linear(dim+edge_dim+time_dim,dim)
        self.attention=nn.MultiheadAttention(dim,heads,batch_first=True)
        self.merge=MLP(2*dim,dim,dim)

    def forward(self,node,query_time,neighbors,mask):
        query=self.query(torch.cat([node,query_time],-1))
        context=self.context(neighbors)
        # Avoid a fully masked softmax, then discard the dummy output.
        empty=~mask.any(1)
        valid=mask.clone()
        valid[:,0]|=empty
        out,_=self.attention(query[:,None],context,context,
            key_padding_mask=~valid,need_weights=False)
        message=out[:,0].masked_fill(empty[:,None],0)
        return self.merge(torch.cat([node,message],-1))

class RecentExpert(nn.Module):
    def __init__(self,input_dim,dim,length):
        super().__init__()
        self.project=nn.Linear(input_dim,dim)
        self.mixer=GraphMixer_MLPMixerBlock(length,dim)
        self.output=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,dim),nn.ReLU())

    def forward(self,events,mask):
        tokens=self.project(events).masked_fill(~mask.unsqueeze(-1),0)
        out=self.output(self.mixer(tokens).mean(1))
        return out.masked_fill(~mask.any(1,keepdim=True),0)

class BehaviorRouter(nn.Module):
    def __init__(self,node_dim,dim,count,top_k):
        super().__init__()
        if not 1<=top_k<=count:
            raise ValueError("top_k must be between 1 and the number of experts")
        self.top_k=top_k
        self.gate=nn.Linear(5*dim+node_dim,count,bias=False)
        self.noise=nn.Linear(5*dim+node_dim,count,bias=False)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.noise.weight)

    @staticmethod
    def cv_squared(values):
        return values.var()/(values.mean().square()+1e-10)

    def forward(self,memory,spatial,recent,features):
        s,r=spatial.mean(1),recent.mean(1)
        x=torch.cat([memory,s,r,memory+s+r,memory*s*r,features],-1)
        clean=self.gate(x)
        scores=clean
        if self.training:
            std=F.softplus(self.noise(x))+0.01
            scores=clean+torch.randn_like(clean)*std

        k=self.top_k
        values,indices=scores.topk(min(k+1,scores.size(1)),dim=1)
        weights=torch.zeros_like(scores).scatter(
            1,indices[:,:k],values[:,:k].softmax(1))
        load=(weights>0).float().sum(0)
        if self.training and k<scores.size(1):
            # Selection probability conditioned on the other experts' noise.
            cutoff=torch.where(weights>0,values[:,k:k+1],values[:,k-1:k])
            load=torch.special.ndtr((clean-cutoff)/std).sum(0)
        balance=self.cv_squared(weights.sum(0))+self.cv_squared(load)
        experts=torch.cat([memory[:,None],spatial,recent],1)
        return (experts*weights.unsqueeze(-1)).sum(1),balance
