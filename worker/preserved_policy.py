"""A frozen trajectory actor with optional, locally estimated paired score gains."""
import torch
from torch import nn
from token_policy import Policy

TREES, DEPTH = 5, 3


class GainTrees(nn.Module):
    def __init__(self):
        super().__init__()
        nodes = 2**(DEPTH+1)-1
        self.register_buffer('column',torch.zeros(TREES,nodes,dtype=torch.long))
        self.register_buffer('threshold',torch.zeros(TREES,nodes))
        self.register_buffer('mean',torch.zeros(TREES,nodes))
        self.register_buffer('error',torch.zeros(TREES,nodes))

    def forward(self,x,penalty):
        # Every tree is stored as a complete binary tree; an early leaf has
        # identical descendant values. Rows from different games never mix.
        flat=x.reshape(-1,x.shape[-1])
        row=torch.arange(len(flat),device=x.device)[:,None]
        tree=torch.arange(TREES,device=x.device)[None,:]
        node=torch.zeros((len(flat),TREES),dtype=torch.long,device=x.device)
        for _ in range(DEPTH):
            right=flat[row,self.column[tree,node]]>self.threshold[tree,node]
            node=node*2+1+right.long()
        return (self.mean[tree,node]-penalty*self.error[tree,node]).mean(1).reshape(x.shape[:-1])


class PreservedPolicy(Policy):
    preserve_parent = True

    def __init__(self,weights,mode='off',penalty=1.,margin=0.):
        super().__init__('transformer',weights)
        self.requires_grad_(False)
        self.board_gain=GainTrees()
        self.menu_gain=GainTrees()
        self.configure(mode,penalty,margin)

    def configure(self,mode,penalty,margin):
        if mode not in ('off','fresh','board','joint','once','fresh-once'):
            raise ValueError(mode)
        self.mode,self.penalty,self.margin=mode,penalty,margin

    def components(self,state,rows,actions):
        old=state.clone()
        old[:,:,38:40]=0
        old[:,0,37]=0
        logits,value=super().forward(old,rows,actions)
        first=(state[:,0,7:9].sum(1)>0)&(state[:,0,38]==0)
        return logits,value,first

    def gains(self,state,rows,actions,penalty):
        # Same 69 raw columns as the archived branch records. The cut candidate
        # describes the fish, intent and quantities for the board comparison.
        context=torch.cat((state[:,0,:18],state[:,0,38:40],state[:,1:3,38],state[:,8,:3]),1)
        cut=(rows*(actions==33).unsqueeze(-1)).sum(1)
        board=self.board_gain(torch.cat((cut,context),1),penalty)
        menu=self.menu_gain(torch.cat((rows,context[:,None].expand(-1,rows.shape[1],-1)),2),penalty)
        return board,menu

    def forward(self,state,rows,actions):
        z,v,first=self.components(state,rows,actions)
        board_logits=(actions==33).to(z.dtype)
        if self.mode!='off':
            board,menu=self.gains(state,rows,actions,self.penalty)
            leave=board>self.margin
            if self.mode in ('fresh','fresh-once'):
                leave=leave&(state[:,0,39]>0)
            if self.mode in ('once','fresh-once'):
                leave=leave&(state[:,0,37]==0)
            board_logits=torch.where(leave[:,None],(actions==32).to(z.dtype),board_logits)
            if self.mode=='joint':
                eligible=((actions==28)&(state[:,1,38:39]==0))|((actions==29)&(state[:,2,38:39]==0))
                eligible.scatter_(1,z.argmax(1,keepdim=True),False)
                gains=menu.masked_fill(~eligible,-torch.inf)
                gain,index=gains.max(1,keepdim=True)
                switch=(gain>self.margin)&(state[:,0,6:7]==0)
                override=z.scatter(1,index,z.amax(1,keepdim=True)+1)
                z=torch.where(switch,override,z)
        return torch.where(first[:,None],board_logits,z).masked_fill(actions<0,-10000.),v
