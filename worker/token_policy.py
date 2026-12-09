"""Candidate-ranking actor/critic for structured kitchen observations."""
import torch
from torch import nn
from torch.nn import functional as F
from token_state import TOKENS, WIDTH

class Encoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Linear(d, 3*d)
        self.out = nn.Linear(d, d)
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.feed = nn.Sequential(nn.Linear(d, d*2), nn.GELU(), nn.Linear(d*2, d))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b,n,3,4,d//4).permute(2,0,3,1,4).unbind(0)
        y = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
        x = x + self.out(y.transpose(1,2).reshape(b,n,d))
        return x + self.feed(self.n2(x))

class Policy(nn.Module):
    def __init__(self, arch, baseline):
        super().__init__()
        d = 64
        self.raw_only = arch.endswith("-raw")
        self.attention = arch.startswith("transformer")
        if not self.raw_only:
            self.prior = nn.Parameter(torch.as_tensor(baseline.copy(), dtype=torch.float32))
        self.token = nn.Linear(WIDTH, d)
        self.identity = nn.Parameter(torch.randn(TOKENS, d) * .10)
        self.action = nn.Embedding(34, d)
        if not self.raw_only:
            self.candidate = nn.Linear(44, d)
        if self.attention:
            self.encoder = nn.Sequential(Encoder(d), Encoder(d), nn.LayerNorm(d))
            self.query = nn.Linear(d, d)
            self.kv = nn.Linear(d, 2*d)
        else:
            self.context = nn.Sequential(nn.Flatten(), nn.Linear(TOKENS*d, 72), nn.GELU(),
                                         nn.Linear(72, d), nn.LayerNorm(d))
        self.actor = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.critic = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.normal_(self.actor[-1].weight, std=.012)
        nn.init.zeros_(self.actor[-1].bias)

    def action_features(self, state, rows, actions):
        b, n = actions.shape
        idx = actions.clamp_min(0).long()
        token = self.token(state) + self.identity
        z = self.encoder(token) if self.attention else token
        context = z[:, 0] if self.attention else self.context(z)
        fish = torch.where(idx<28, 1+idx//4, torch.where(idx<31, idx-27, 0))
        plate = torch.where(idx<28, 10+idx%4, 0)
        if getattr(self, 'bind_board', False):
            board = idx >= 32
            fish = torch.where(board, 1+state[:,0,7:14].argmax(1)[:,None], fish)
            target = state[:,0,14:18]
            plate = torch.where(board & (target.sum(1)[:,None]>0), 10+target.argmax(1)[:,None], plate)
        batch = torch.arange(b, device=z.device)[:, None]
        q = self.action(idx)
        if not self.raw_only:
            q = q + self.candidate(rows)
        q = q + z[batch,fish] + z[batch,plate]
        if self.attention:
            k, v = self.kv(z).view(b,TOKENS,2,4,16).permute(2,0,3,1,4).unbind(0)
            qs = self.query(q).view(b,n,4,16).transpose(1,2)
            att = F.scaled_dot_product_attention(qs.contiguous(), k.contiguous(), v.contiguous())
            q = q + att.transpose(1,2).reshape(b,n,64)
        return q + context[:,None], context

    def forward(self, state, rows, actions):
        features, context = self.action_features(state, rows, actions)
        return self.outputs(state, rows, actions, features, context)

    def outputs(self, state, rows, actions, features, context):
        logits = self.actor(features).squeeze(-1)
        if not self.raw_only:
            logits = logits + torch.tanh(rows @ self.prior[:-1]) @ self.prior[-1]
        value = self.critic(context).squeeze(-1) + state[:,0,0]*75.
        return logits.masked_fill(actions < 0, -10000.), value
