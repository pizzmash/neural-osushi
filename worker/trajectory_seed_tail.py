"""Bounded last pass for seeds that may allow one more serving beyond 8,200."""
import json
import numpy as np
from planning_env import END_FRAME
from trajectory_seed_candidates import ScreeningKitchen, ROOT, OUT, composition


class PrunedKitchen(ScreeningKitchen):
    limits = {}

    def step(self, action):
        prior = self.deliveries
        observation, reward, done, truncated, info = super().step(action)
        if self.deliveries != prior and self.frame > self.limits.get(self.deliveries, END_FRAME):
            # Abandon a screening trial that fell behind the pace of the previous high seeds.
            # No abandoned score is used in the candidate list or native extrema.
            done = True
        return observation, reward, done, truncated, info


def profiles(net, seeds):
    from search_core import Position
    from token_state import ObservationHistory
    milestones = (10, 24, 38, 52, 66, 80)
    output = []
    for start in range(0, len(seeds), 128):
        states = []
        timings = []
        for seed in seeds[start:start+128]:
            env = ScreeningKitchen()
            env.reset(int(seed))
            states.append(Position(env, ObservationHistory()))
            timings.append({})
        live = list(range(len(states)))
        while live:
            _, ids, logits, _ = net.observe([states[i] for i in live])
            next_live = []
            for j, i in enumerate(live):
                env = states[i].env
                env.step(int(ids[j, logits[j].argmax()]))
                if env.deliveries in milestones:
                    timings[i].setdefault(env.deliveries, env.frame)
                if env.frame < END_FRAME:
                    next_live.append(i)
            live = next_live
        output.extend((p.env.points, times) for p, times in zip(states, timings))
    return output


def main():
    import token_rollout
    import torch
    from offline_eval import DirectInference
    from search_core import digest, publish
    from train_tokens import make_agent

    def read(p):
        return json.loads(p.read_text())
    plan = read(OUT/'plan.json')
    ck = ROOT/'results/offline-policy-v2/trajectory/best.pt'
    if digest(ck) != plan['sha256']:
        raise ValueError('Changed checkpoint')
    candidates = read(OUT/'screen.json')['candidates'] + read(OUT/'screen-extended.json')['candidates']
    training = [c['seed'] for c in candidates if c['projection'] >= 8200]
    # CPU profiling before the fork keeps the workers independent of the GPU context.
    probe = DirectInference(ck, 'cpu')
    previous = profiles(probe, training)
    limits = {k: round(float(np.quantile([t[k] for s,t in previous if s >= 8200], .90))) + 6
              for k in (10, 24, 38, 52, 66)}
    PrunedKitchen.limits = limits
    original = token_rollout.PlanningEnv
    token_rollout.PlanningEnv = PrunedKitchen
    try:
        pool = token_rollout.Pool(128, 3)
    finally:
        token_rollout.PlanningEnv = original
    try:
        torch.set_num_threads(1)
        net = DirectInference(ck, 'cuda')
        choose = make_agent(net.net, 'cuda', 'greedy', None, torch)
        archive = [r for r in read(ROOT/'results/offline-policy-v2/native.json') if r['model']==plan['model']]
        x = composition([r['seed'] for r in archive]); y = np.array([r['score'] for r in archive])
        mean = x.mean(0); centered = x - mean
        weights = np.linalg.solve(centered.T @ centered + 500 * np.eye(x.shape[1]), centered.T @ (y-y.mean()))
        domain = np.arange(13000000, 13000000 + 524288)
        rough = np.concatenate([(composition(piece) - mean) @ weights for piece in np.array_split(domain, 8)])
        ordered = np.argsort(-rough, kind='stable')
        rng = np.random.default_rng(48231)
        sample = domain[np.r_[ordered[:16384], rng.choice(ordered[16384:131072], 16384, replace=False)]]
        rng.shuffle(sample)
        qualified = []
        for offset in range(0, len(sample), pool.n):
            block = sample[offset:offset+pool.n]
            scores = pool.run(block, False, choose)[0][:, 0]
            qualified.extend((int(s), int(q)) for s, q in zip(block, scores) if q >= 8200)
            count = offset + len(block)
            if count % 4096 == 0:
                n_over = sum(q > 8200 for _,q in qualified)
                print('Tail screening', count, 'qualified', len(qualified), 'over', n_over, flush=True)
                if count >= 8192 and n_over >= 3:
                    break
        shortlist = [seed for seed, _ in qualified]
        detailed = profiles(net, shortlist)
        ranked = sorted(((q, t.get(80, END_FRAME), s) for s,(q,t) in zip(shortlist,detailed)),
                        key=lambda z: (-z[0], z[1], z[2]))[:16]
        publish(OUT/'screen-tail.json', dict(sha256=plan['sha256'], domain=len(domain), sampled=count,
                pace_limits=limits, qualified=len(qualified), candidates=[dict(seed=s, projection=q, frame80=f) for q,f,s in ranked]))
        print('Final candidates', ranked, flush=True)
    finally:
        pool.close()


if __name__ == '__main__':
    main()
