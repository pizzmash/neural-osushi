"""Same-size, randomly initialized policy for the complete board decision space."""
import numpy as np
import torch
from token_policy import Policy


class FreshPolicy(Policy):
    preserve_parent = True
    bind_board = True

    def __init__(self, shape):
        super().__init__('transformer', np.zeros(shape, np.float32))
        # A random feature prior, with both matrices trainable from step one.
        with torch.no_grad():
            torch.nn.init.xavier_uniform_(self.prior[:-1])
            torch.nn.init.normal_(self.prior[-1], std=.03)


class ClockDistilledPolicy(FreshPolicy):
    """Reuse 19 dormant input columns as a time-dependent action readout."""
    def forward(self, state, rows, actions):
        features, context = self.action_features(state, rows, actions)
        logits, value = self.outputs(state, rows, actions, features, context)
        # Columns 18..36 of every input token are zero for this no-forecast model.
        # A triangular basis fades to zero at 36 s. No parent copy is needed.
        seconds = state[:, 0, 0] * 180.
        spacing = 36. / 19
        centers = torch.arange(19, device=state.device, dtype=state.dtype) * spacing
        basis = (1. - (seconds[:, None]-centers).abs()/spacing).clamp_min(0.)
        readout = basis @ self.token.weight[:, 18:37].T
        hidden = torch.nn.functional.layer_norm(features, (features.shape[-1],))
        adjustment = (hidden * readout[:, None]).sum(-1)
        return (logits + adjustment).masked_fill(actions < 0, -10000.), value


class PairedGainPolicy(FreshPolicy):
    """Single-pass estimates of the score gain over the incumbent legal action."""
    threshold = 8.

    def comparison_inputs(self, state, rows, actions):
        h, context = self.action_features(state, rows, actions)
        prior, value = self.outputs(state, rows, actions, h, context)
        incumbent = prior.argmax(1)
        batch = torch.arange(len(state), device=state.device)
        h = torch.nn.functional.layer_norm(h, (64,))
        # Pairwise evidence includes learned context, costs, current orders, time
        # and the model's initial preference. Everything is available at decision time.
        relative = rows - rows[batch, incumbent, None]
        columns = [1,2,3,4,14,15,17,18,20,21,22,23,24,25,26,27,28,29,30,31,32,33,35,36,38,39,40,41,42,43]
        clock = state[:,0,0:1]*180
        timing = torch.cat([clock/180, (clock/45).clamp(max=1), (clock/12).clamp(max=1)],1)
        timing = timing[:,None].expand(-1,actions.shape[1],-1)
        log_gap = (prior-prior[batch,incumbent,None]).clamp(-16,0)/5.
        comparison = torch.cat((h[:,:,:15], (h-h[batch,incumbent,None])[:,:,:15],
                                relative[:,:,columns], timing, log_gap[:,:,None]),2)
        return comparison,prior,value

    def estimated_gain(self, comparison, weights):
        hidden = torch.nn.functional.silu(comparison @ weights[:,:18] + weights[:18,18])
        return hidden @ weights[18:36,18]

    def forward(self, state, rows, actions):
        comparison, prior, value = self.comparison_inputs(state,rows,actions)
        gain = self.estimated_gain(comparison,self.token.weight[:,18:37])*50.
        incumbent = prior.argmax(1,keepdim=True)
        gain = gain-gain.gather(1,incumbent)
        # Penalize distant proposals modestly, including unmeasured low-ranked actions.
        evidence = gain + 1.5*(prior-prior.gather(1,incumbent))
        evidence = evidence.masked_fill(actions<0,-10000.)
        top = evidence.argmax(1,keepdim=True)
        accepted = evidence.gather(1,top)>self.threshold
        boost = (prior.gather(1,incumbent)-prior.gather(1,top)+.1)*accepted
        return prior.scatter_add(1,top,boost),value


class PlanReadout(FreshPolicy):
    """Use the unused forecast columns to learn bounded corrections to candidate rankings."""
    broad = False

    def inputs(self, state, rows, actions, features, logits):
        b = torch.arange(len(actions), device=actions.device)
        top = logits.argmax(1)
        a = actions[b,top]
        rice, nori = state[:,8], state[:,9]
        t = state[:,0,0] * 180.
        available = (rice[:,0]>0) & (rice[:,1]==0)
        waiting = a==31
        blocked = (a>=12) & (a<20) & ((nori[:,0]==0) | (nori[:,1]>0))
        returning = (a==32) & (state[:,0,38]==0) & (state[:,0,39]==0) & available
        # Scope controls where a learned correction may apply. No action is prescribed.
        hours = torch.arange(8, device=t.device, dtype=t.dtype)
        clock = (1.-(t[:,None]/1.5-hours).abs()).clamp_min(0.)
        late = (t<=30.) & available & (rice[:,0]<=3.01/14.)
        if not self.broad:
            clock = torch.zeros_like(clock)
            late = torch.zeros_like(late)
        context = torch.stack([waiting,blocked,returning,late,late & (rice[:,3]>0),
            waiting & available, blocked & available, waiting & (t<20),
            blocked & (t<20), returning & (t<20), late & (t<12)],dim=1)
        gates = torch.cat([context.to(t.dtype),clock],dim=1)
        h = torch.nn.functional.layer_norm(features,(64,))
        raw = torch.cat([rows,h[:,:,:20]*.45],dim=2)
        return raw-raw[b,top,None], gates

    def correct(self, prior, actions, relative, gates):
        w = gates @ self.token.weight[:,18:37].T
        change = (relative*w[:,None]).sum(2)
        return (prior+8.*torch.tanh(change/8.)).masked_fill(actions<0,-10000.)

    def forward(self,state,rows,actions):
        h,context = self.action_features(state,rows,actions)
        prior,value = self.outputs(state,rows,actions,h,context)
        rel,gates = self.inputs(state,rows,actions,h,prior)
        return self.correct(prior,actions,rel,gates),value


class LatePlanReadout(PlanReadout):
    broad = True


def fresh_class(arch):
    return {'fresh-trim': FreshPolicy, 'fresh-trim-clock': ClockDistilledPolicy,
            'plan-local': LatePlanReadout, 'plan-focus': PlanReadout,
            'fresh-trim-gain': PairedGainPolicy}[arch]
