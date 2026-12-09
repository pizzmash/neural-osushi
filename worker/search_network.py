"""A direct Transformer policy that predicts paired score gains over a frozen proposal."""
import torch
from torch import nn
from token_policy import Encoder,Policy

class RegretPolicy(nn.Module):
    def __init__(self,baseline,threshold=12.,shortlist=4):
        super().__init__()
        self.base=Policy("transformer-raw",baseline)
        self.base.requires_grad_(False)
        self.threshold=float(threshold);self.shortlist=int(shortlist)
        self.token=nn.Linear(40,32);self.identity=nn.Parameter(torch.randn(14,32)*.08)
        self.encoder=nn.Sequential(Encoder(32),Encoder(32),nn.LayerNorm(32))
        self.feature=nn.Sequential(nn.Linear(128+5*32+1,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,64),nn.GELU())
        self.gain=nn.Linear(64,1)
        self.value=nn.Sequential(nn.Linear(32,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.gain.bias);nn.init.normal_(self.gain.weight,std=.005)
        nn.init.zeros_(self.value[-1].weight);nn.init.zeros_(self.value[-1].bias)
    def estimates(self,state,rows,actions):
        batch=torch.arange(len(actions),device=actions.device)
        with torch.no_grad():
            h,c=self.base.action_features(state,rows,actions)
            prior=self.base.actor(h).squeeze(-1).masked_fill(actions<0,-10000.)
            v=self.base.critic(c).squeeze(-1)+state[:,0,0]*75.
        top=prior.argmax(1);base=h[batch,top][:,None,:]
        t=self.encoder(self.token(state)+self.identity)
        ids=actions.clamp_min(0).long()
        fish=torch.where(ids<28,1+ids//4,torch.where(ids<31,ids-27,0))
        plate=torch.where(ids<28,10+ids%4,0)
        n=actions.shape[1]
        global_tokens=t[:,[0,8,9]].reshape(len(actions),1,96).expand(-1,n,-1)
        gap=(prior-prior[batch,top,None]).clamp(-30,0)/5.
        features=torch.cat([h,h-base,global_tokens,t[batch[:,None],fish],t[batch[:,None],plate],gap[:,:,None]],2)
        gain=self.gain(self.feature(features)).squeeze(-1)
        return prior,gain,v+self.value(t[:,0]).squeeze(-1)
    def forward(self,state,rows,actions):
        prior,gain,value=self.estimates(state,rows,actions)
        batch=torch.arange(len(actions),device=actions.device);top=prior.argmax(1)
        diff=60.*(gain-gain[batch,top,None])
        shortlist=prior.topk(min(self.shortlist,prior.shape[1]),dim=1).indices
        legal=torch.zeros_like(prior,dtype=torch.bool).scatter(1,shortlist,True)&(actions>=0)
        best=diff.masked_fill(~legal,-10000.).argmax(1)
        excess=diff[batch,best]-self.threshold
        # Keep the proposal probabilities for unaltered decisions and every other
        # candidate. Only a sufficiently valuable predicted alternative moves to the top.
        score=prior.clone()
        raised=prior[batch,top]+.1+excess.clamp_min(0)/40.
        score[batch,best]=torch.where(excess>0,raised,prior[batch,best])
        return score,value
