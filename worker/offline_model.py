"""Single-pass action advantage adapter on the frozen Transformer's action embeddings."""
import numpy as np
import torch
from torch import nn
from token_policy import Policy
from token_rollout import BASE


class AdvantageTransformer(nn.Module):
    def __init__(self, baseline, threshold=10., horizon=32., prior_cost=2.):
        super().__init__()
        self.base=Policy('transformer-raw',baseline)
        self.base.requires_grad_(False)
        self.threshold=threshold
        self.horizon=horizon
        self.prior_cost=prior_cost
        self.register_buffer('centers',torch.arange(0,42,1.5))
        # Each legal move receives its target's exact ticket and fish observations,
        # its cooking/movement features, and the same embedded game context.
        self.project=nn.Sequential(nn.Linear(64+44+17+18+28+4,128),nn.LayerNorm(128),nn.GELU(),
                                   nn.Linear(128,96),nn.LayerNorm(96),nn.GELU())
        self.compare=nn.Sequential(nn.Linear(96*3,96),nn.GELU(),nn.Linear(96,1))
        nn.init.normal_(self.compare[-1].weight,std=.002);nn.init.zeros_(self.compare[-1].bias)

    def estimates(self,state,rows,actions):
        with torch.no_grad():
            h,c=self.base.action_features(state,rows,actions)
            z=self.base.actor(h).squeeze(-1).masked_fill(actions<0,-10000.)
            v=self.base.critic(c).squeeze(-1)+state[:,0,0]*75.
        ids=actions.long().clamp_min(0)
        board=state[:,0,7:14].argmax(1)
        intent=state[:,0,14:18].argmax(1)
        fish=torch.where(ids<28,ids//4,torch.where(ids<31,ids-28,board[:,None]))
        plate=torch.where(ids<28,ids%4,intent[:,None])
        batch=torch.arange(len(ids),device=ids.device)
        ingredient=state[batch[:,None],1+fish,:17]
        order=state[batch[:,None],10+plate,:18]
        seconds=state[:,0,0]*180.
        clock=torch.exp(-.5*((seconds[:,None]-self.centers)/1.8)**2)
        incumbent=z.argmax(1)
        gap=(z-z[batch,incumbent,None]).clamp(-25,0)/6
        extra=torch.stack((gap,state[:,0,0,None].expand_as(gap),state[:,8,2,None].expand_as(gap),
                           state[:,9,2,None].expand_as(gap)),2)
        hidden=self.project(torch.cat((h,rows,ingredient,order,clock[:,None].expand(-1,ids.shape[1],-1),extra),2))
        ref=hidden[batch,incumbent,None].expand_as(hidden)
        context=hidden.masked_fill((actions<0)[:,:,None],-10000.).amax(1,keepdim=True).expand_as(hidden)
        q=self.compare(torch.cat((hidden,hidden-ref,context),2)).squeeze(-1)
        return z,v,q-q[batch,incumbent,None]

    def forward(self,state,rows,actions):
        z,v,adv=self.estimates(state,rows,actions)
        top=z.argmax(1);b=torch.arange(len(z),device=z.device)
        gain=(adv*60+self.prior_cost*(z-z[b,top,None])).masked_fill(actions<0,-10000.)
        keep=(state[:,0,0]*180>self.horizon)
        gain=gain.clone();gain[b,top]=self.threshold
        return torch.where(keep[:,None],z,gain),v


def load_direct(path,device='cpu'):
    spec=torch.load(path,map_location='cpu')
    weights=np.loadtxt(BASE,delimiter=',')
    if spec['arch']=='offline-advantage':
        net=AdvantageTransformer(weights,spec['threshold'],spec['horizon'],spec['prior_cost'])
    else:
        net=Policy(spec['arch'],weights)
    net.load_state_dict(spec['state'])
    return net.to(device).eval()
