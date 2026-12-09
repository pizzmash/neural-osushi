"""Trajectory Transformer with a score-difference predictor for first-cut decisions."""
import torch
from torch import nn
from token_policy import Policy


class FullTrimPolicy(Policy):
    """All strategic decisions share the trainable trajectory encoder."""
    def __init__(self, baseline):
        super().__init__('transformer', baseline)
        self.first_cut = nn.Linear(64, 1)
        nn.init.zeros_(self.first_cut.weight)
        nn.init.constant_(self.first_cut.bias, 2.2)

    def forward(self, state, rows, actions):
        features, context = self.action_features(state, rows, actions)
        z, v = self.outputs(state, rows, actions, features, context)
        first = (state[:,0,7:9].sum(1)>0) & (state[:,0,38]==0)
        # This log-odds head compares continue to leave at the new decision.
        # Its initial greedy action reproduces the original first cut.
        first_logits = torch.where(actions==33,self.first_cut(features).squeeze(-1),0.)
        return torch.where(first[:,None],first_logits,z).masked_fill(actions<0,-10000.),v


class TrimPolicy(Policy):
    def __init__(self, baseline, margin=0., cut_context=False):
        super().__init__('transformer', baseline)
        self.requires_grad_(False)
        self.margin = margin
        self.fresh_margin = self.reentry_margin = None
        self.cut_context = cut_context
        # The inherited encoder reads exactly the inputs it saw in training.
        # Each candidate also sees the new slab/visit observations in the adapter.
        self.gain = nn.Sequential(nn.Linear(64 + 44 + 18 + 4 + 4, 64), nn.LayerNorm(64),
                                  nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    def representation(self, state, rows, actions):
        old = state.clone()
        old[:, :, 38:] = 0
        old[:,0,37] = 0
        with torch.no_grad():
            h, c = self.action_features(old, rows, actions)
            z = self.actor(h).squeeze(-1) + torch.tanh(rows @ self.prior[:-1]) @ self.prior[-1]
            z = z.masked_fill(actions < 0, -10000.)
            v = self.critic(c).squeeze(-1) + old[:,0,0]*75.
        gap = ((z - z.amax(1, keepdim=True)) / 8.).clamp(-3., 0.)
        context = torch.cat((state[:,0,:18], state[:,0,38:40], state[:,1:3,38],
                             state[:,8,0:3]), dim=1)
        expanded = context[:,None].expand(-1,actions.shape[1],-1)
        if self.cut_context:
            # Action 32's original candidate row is all zero. The competing cut
            # carries its fish, pending order, ready slices, demand and capacity.
            cut_row = (rows*(actions==33).unsqueeze(-1)).sum(1,keepdim=True)
            rows = torch.where((actions==32).unsqueeze(-1),cut_row,rows)
        return z, v, torch.cat((h,rows,expanded,gap.unsqueeze(-1)),dim=2)

    def forward(self, state, rows, actions):
        z, v, features = self.representation(state, rows, actions)
        before_first = (state[:,0,7:9].sum(1)>0) & (state[:,0,38]==0)
        pred = self.gain(features).squeeze(-1)*100.
        # The menu label measures deliberately entering a fresh slab against
        # trajectory's original action. All original choices remain available.
        eligible = ((actions==28) & (state[:,1,38:39]==0) |
                    (actions==29) & (state[:,2,38:39]==0))
        best = z.argmax(1,keepdim=True)
        eligible.scatter_(1,best,False)
        menu = pred.masked_fill(~eligible,-10000.).scatter(1,best,self.margin)
        fresh = self.margin if self.fresh_margin is None else self.fresh_margin
        revisit = self.margin if self.reentry_margin is None else self.reentry_margin
        board_margin = torch.where(state[:,0,39:40]>0,fresh,revisit)
        board = torch.where(actions==32,pred,board_margin)
        board = board.masked_fill(actions<0,-10000.)
        logits = torch.where((state[:,0,6]==0)[:,None],menu,z)
        return torch.where(before_first[:,None],board,logits), v
