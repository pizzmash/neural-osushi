"""Parallel CPU environments, shared observations, and batched accelerator inference."""
import ctypes
import multiprocessing as mp
import os
import traceback
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from planning_env import PlanningEnv, END_FRAME, OUT
from token_state import ObservationHistory, OPTIONS, TOKENS, WIDTH, simulation_state, pack

BASE = OUT / "sim-ppo-v1/stage-4.csv"
RUN = OUT / "token-policy-v1"
FIELDS = (("state", (TOKENS, WIDTH), np.float32, ctypes.c_float),
          ("x", (OPTIONS, 44), np.float32, ctypes.c_float),
          ("actions", (OPTIONS,), np.int16, ctypes.c_short),
          ("reward", (), np.float32, ctypes.c_float), ("dt", (), np.float32, ctypes.c_float))
METRICS = ("score", "wrong", "delivered", "wait_s", "wait_decisions", "long_waits",
           "prep_no_rice", "continue_cuts", "finish_decisions", "finish_last10", "prep", "bonus_points",
           "prep_beyond_open_demand", "service_other_during_nori_refill", "service_other_during_raw_refill",
           "advance_partly_served", "immediate_repeat_fish", "fish_switches")
TRIM_METRICS = ("fresh_entries", "fresh_returns", "reentries", "reentry_returns")

def views(buffers, n):
    return {key: np.frombuffer(buffer, dtype=dtype).reshape(n, *shape)
            for (key, shape, dtype, _), buffer in zip(FIELDS, buffers)}

def worker(pipe, buffers, n, trim_decisions, preserve_parent=False):
    shared = views(buffers, n)
    try:
        while True:
            msg = pipe.recv()
            if msg is None:
                break
            seeds, forecast = msg
            envs = [PlanningEnv(trim_decisions=trim_decisions) for seed in seeds]
            histories = [ObservationHistory(preserve_parent) for e in envs]
            stats = np.zeros((len(envs), len(METRICS) + (len(TRIM_METRICS) if trim_decisions else 0)))
            streak = np.zeros(len(envs))
            last_fish = [-1]*len(envs)
            live = list(range(len(envs)))
            for i,e in enumerate(envs):
                e.reset(int(seeds[i]))
            while live:
                shared["actions"].fill(-1)
                for i in live:
                    e = envs[i]
                    ids, x = e.candidates(44)
                    shared["x"][i], shared["actions"][i] = pack(x, ids)
                    shared["state"][i] = simulation_state(e, histories[i], forecast)
                pipe.send(True)
                choices = pipe.recv()
                next_live = []
                for i in live:
                    e, s = envs[i], stats[i]
                    a = int(shared["actions"][i, choices[i]])
                    if trim_decisions and e.first_cut_ticks is not None:
                        offset = len(METRICS) + (0 if e.visit_trim else 2)
                        s[offset] += 1
                        s[offset+1] += a == 32
                    start = e.frame
                    p = a%4 if a<28 else e.intent if a==32 else None
                    finishing = p is not None and len(e.given[p])==2
                    s[6] += 28<=a<31 and e.stock[7]==0
                    s[7] += a==33
                    if a==33 and e.intent is not None:
                        finishing = len(e.given[e.intent])==2
                    s[10] += 28<=a<31
                    fish = a//4 if a<28 else e.board if a in (32,33) else -1
                    plate = a%4 if a<28 else e.intent if a in (32,33) else None
                    partly_served = plate is not None and len(e.given[plate])==1
                    nori_busy = e.refilling[8]
                    raw_busy = any(flag and k!=fish for k,flag in enumerate(e.refilling[:7]))
                    if 28<=a<31:
                        item=a-28
                        demand=sum(row[item] for row in e.counts())
                        s[12] += e.fillets.count(item)>=demand
                    delivered = e.deliveries
                    _, reward, done, _, _ = e.step(a)
                    if e.deliveries > delivered:
                        s[13] += nori_busy and fish not in (3,4)
                        s[14] += raw_busy
                        s[15] += partly_served
                        s[16] += last_fish[i]==fish
                        s[17] += last_fish[i]>=0 and last_fish[i]!=fish
                        last_fish[i]=fish
                    s[8] += finishing and e.deliveries > delivered
                    s[9] += finishing and e.deliveries > delivered and start >= END_FRAME-600
                    dt = (e.frame-start)/60.
                    if dt <= 0:
                        raise RuntimeError("Strategic action did not advance")
                    shared["reward"][i], shared["dt"][i] = reward/100., dt
                    if a==31:
                        s[3] += dt
                        s[4] += 1
                        s[5] += streak[i] < 2 <= streak[i] + dt
                        streak[i] += dt
                    else:
                        streak[i] = 0.
                    if not done:
                        next_live.append(i)
                    else:
                        s[:3] = [e.points, e.wrong, e.deliveries]
                        unpaid = sum(arg for _,_,_,kind,arg in e._queue if kind=="points" and arg in (10,70))
                        s[11] = e.points - (70*e.deliveries - 60*e.wrong - unpaid)
                live = next_live
            shared["actions"].fill(-1)
            pipe.send(stats)
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()

class Pool:
    def __init__(self, n, workers, *, trim_decisions=False, preserve_parent=False):
        # Created before CUDA initialization. Workers never import torch.
        ctx = mp.get_context("fork")
        self.parts = []
        self.n = n
        self.metrics = METRICS + (TRIM_METRICS if trim_decisions else ())
        for group in np.array_split(np.arange(n), min(workers, n)):
            k = len(group)
            buffers = [ctx.RawArray(ctype, int(k*np.prod(shape))) for _,shape,_,ctype in FIELDS]
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child,buffers,k,trim_decisions,preserve_parent), daemon=True)
            proc.start()
            child.close()
            self.parts.append((group,parent,proc,views(buffers,k)))

    def close(self):
        for _,p,proc,_ in self.parts:
            if proc.is_alive():
                try: p.send(None)
                except (EOFError, BrokenPipeError): pass
        for _,p,proc,_ in self.parts:
            proc.join(3)
            if proc.is_alive():
                proc.terminate()
                proc.join()
            p.close()

    def run(self, seeds, forecast, decide, collect=False, *, indexed=False):
        if len(seeds)!=self.n:
            raise ValueError("Rollout batch size mismatch")
        running = []
        results = np.zeros((self.n,len(self.metrics)))
        for part in self.parts:
            g,p,_,_ = part
            p.send(([int(seeds[i]) for i in g],forecast))
            running.append(part)
        frames = []
        previous = None
        while running:
            pending = []
            for part in running:
                g,p,_,v = part
                msg = p.recv()
                if isinstance(msg,str): raise RuntimeError(msg)
                if collect and previous is not None:
                    previous["reward"][g] = v["reward"]
                    previous["dt"][g] = v["dt"]
                if msg is True: pending.append(part)
                else: results[g] = msg
            running = pending
            if not running: break
            groups = np.concatenate([g for g,_,_,_ in running])
            def cat(k):
                return np.concatenate([v[k] for _,_,_,v in running])
            state, x, actions = cat("state"), cat("x"), cat("actions")
            live = actions[:,0]>=0
            inputs = (state[live], x[live], actions[live])
            j, lp, val = decide(*inputs, groups[live]) if indexed else decide(*inputs)
            choice = np.zeros(len(groups), dtype=np.int16)
            choice[live] = j
            if collect:
                previous = dict(ids=groups[live], state=state[live], x=x[live], actions=actions[live],
                                chosen=j, old=lp, value=val, reward=np.zeros(self.n), dt=np.zeros(self.n))
                frames.append(previous)
            at=0
            for g,p,_,v in running:
                p.send(choice[at:at+len(g)])
                at+=len(g)
        if collect:
            rewards=np.zeros(self.n)
            for f in frames:
                i=f["ids"]
                rewards[i]+=f["reward"][i]*100.
            if not np.allclose(rewards,results[:,0],rtol=0.,atol=.005):
                raise RuntimeError("Rollout rewards did not sum to the official episode scores")
        return results, frames
