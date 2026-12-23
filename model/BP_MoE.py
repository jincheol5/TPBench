"""BP-MoE for batch-end temporal reachability, adapted from rekaBelbA/BP-MoE."""
from bisect import bisect_right

import torch
from torch import nn

from graph import GNN_Graph
from module import MLP,TimeEncoder
from module.BP_MoE_module import BehaviorRouter,RecentExpert,SpatialExpert

class BP_MoE(nn.Module):
    def __init__(self,node_dim,edge_dim,time_dim,latent_dim,embed_dim,
                n_neighbor=10,n_head=2,n_last_event=10,n_spatial=2,
                n_recent=2,top_k=3,aux_weight=0.4):
        super().__init__()
        if min(n_neighbor,n_last_event,n_spatial,n_recent)<1:
            raise ValueError("History lengths and expert counts must be positive")
        self.n_neighbor=n_neighbor
        self.n_last_event=n_last_event
        self.aux_weight=aux_weight
        self.time=TimeEncoder(time_dim,parameter_requires_grad=False)
        self.node=nn.Linear(node_dim,embed_dim,bias=False)
        self.memory_output=nn.Sequential(nn.Dropout(0.1),nn.ReLU())
        self.gru=nn.GRUCell(2*embed_dim+edge_dim+time_dim,embed_dim)
        self.spatial=nn.ModuleList(
            SpatialExpert(embed_dim,edge_dim,time_dim,n_head) for _ in range(n_spatial))
        self.degree_scale=nn.Parameter(torch.stack(
            [torch.ones(embed_dim),torch.zeros(embed_dim)]))
        self.recent=nn.ModuleList(
            RecentExpert(2*node_dim+edge_dim+time_dim,embed_dim,n_last_event)
            for _ in range(n_recent))
        self.router=BehaviorRouter(node_dim,embed_dim,1+n_spatial+n_recent,top_k)
        self.decoder=MLP(2*embed_dim,latent_dim,1)
        self.register_buffer("memory",None)
        self.register_buffer("last_time",None)

    def set_graph(self,graph:GNN_Graph):
        self.graph=graph
        self.n_node=graph.n_node
        self.reset_memory()

    def reset_memory(self):
        self.memory=self.node.weight.new_zeros(self.n_node+1,self.gru.hidden_size)
        self.last_time=torch.zeros(self.n_node+1,dtype=torch.long,device=self.memory.device)

    def update_memory(self,src,dst,event_t,edge):
        """Consume each undirected batch once, before its batch-end queries."""
        nodes=torch.cat([src,dst])
        peers=torch.cat([dst,src])
        times=event_t.repeat(2)
        active,inverse,counts=nodes.unique(return_inverse=True,return_counts=True)
        old=self.memory.detach()
        delta=self.time((times-self.last_time[nodes]).unsqueeze(-1))
        messages=torch.cat([old[nodes],old[peers],self.graph.edge_ft[edge.repeat(2)],delta],-1)
        pooled=messages.new_zeros(len(active),messages.size(1))
        pooled.index_add_(0,inverse,messages)
        updated=self.gru(pooled/counts[:,None],old[active])
        self.memory=old.index_copy(0,active,updated)
        self.last_time.scatter_reduce_(0,nodes,times,reduce="amax")

    def embedding(self,tar,tar_t):
        graph=self.graph
        history=graph.get_temporal_neighbor(
            tar,tar_t,max(self.n_neighbor,self.n_last_event),include_current=True)
        ids=history["neighbor"]
        mask=history["neighbor_mask"]
        edges=graph.edge_ft[history["neighbor_edge"]]
        intervals=self.time(history["neighbor_ts"].unsqueeze(-1))
        features=graph.node_ft[tar]
        peers=graph.node_ft[ids]
        memory=self.memory[tar]
        node=memory+self.node(features)
        context=torch.cat([self.memory[ids]+self.node(peers),edges,intervals],-1)
        zero_time=self.time(torch.zeros_like(tar_t[:,None]))
        # ADS uses the complete observed degree, independent of sampling limits.
        degree=node.new_tensor([bisect_right(graph.in_adj_t[i],t)
            for i,t in zip(tar.tolist(),tar_t.tolist())])
        scale=self.degree_scale[0]+degree.log1p()[:,None]*self.degree_scale[1]
        n=self.n_neighbor
        spatial=torch.stack([expert(node,zero_time,context[:,-n:],mask[:,-n:])
            for expert in self.spatial],1)*scale[:,None]
        events=torch.cat([features[:,None].expand_as(peers),peers,edges,intervals],-1)
        m=self.n_last_event
        recent=torch.stack([expert(events[:,-m:],mask[:,-m:])
            for expert in self.recent],1)
        fused,balance=self.router(self.memory_output(node),spatial,recent,features)
        self.aux_loss=self.aux_weight*balance
        return fused

    def forward(self,src,dst,event_t):
        nodes=torch.cat((src,dst))
        embeddings=self.embedding(nodes,event_t.repeat(2))
        src_vec,dst_vec=embeddings.chunk(2)
        return self.decoder(torch.cat((src_vec,dst_vec),dim=-1)).squeeze(-1)
