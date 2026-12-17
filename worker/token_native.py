"""Loopback-only player bridge for local strategic policies. Inference shares the training code."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
import time
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results/token-policy-v1"

def predict():
    import numpy as np
    import torch
    from token_policy import Policy
    from token_rollout import BASE
    from token_state import ObservationHistory, player_state, pack
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models={}
    history={}
    planners={}
    print("ready",flush=True)
    for line in sys.stdin:
        episode, name, packet=line.rstrip("\r\n").split("\t",2)
        if packet=="close":
            history.pop(episode,None)
            if name in planners:planners[name].close(episode)
            print("closed",flush=True)
            continue
        if name.startswith('@plan/'):
            from search_native import LiveSearch
            if name not in planners:planners[name]=LiveSearch(name)
            if packet=='prepare':
                print('ready',flush=True);continue
            b,p,obs,ids,_=packet.split('|')
            obs=np.fromstring(obs,sep=',',dtype=np.int32)
            ids=np.fromstring(ids,sep=',',dtype=np.int16)
            a=np.full(16,-1,dtype=np.int16);a[:len(ids)]=ids
            planner=planners[name];action=planner.step(episode,int(b),int(p),obs,a,None)
            print(f'{action};{1000*planner.virtual_wait:.4f}' if planner.virtual_clock else action,flush=True)
            continue
        if name not in models:
            ck=torch.load(RUN/name,map_location="cpu")
            if ck['arch']=='search-ranker':
                from search_network import RegretPolicy
                policy=RegretPolicy(np.loadtxt(BASE,delimiter=','),ck['threshold'],ck['shortlist'])
            elif ck['arch']=='trim-trajectory':
                from trim_policy import TrimPolicy
                policy=TrimPolicy(np.loadtxt(BASE,delimiter=','),ck['margin'],ck.get('cut_context',False))
                policy.fresh_margin=ck.get('fresh_margin')
                policy.reentry_margin=ck.get('reentry_margin')
            elif ck['arch']=='full-trim-ppo':
                from trim_policy import FullTrimPolicy
                policy=FullTrimPolicy(np.loadtxt(BASE,delimiter=','))
            elif ck['arch']=='preserved-trajectory':
                from preserved_policy import PreservedPolicy
                policy=PreservedPolicy(np.loadtxt(BASE,delimiter=','),**ck['settings'])
            elif ck['arch'] in ('fresh-trim','fresh-trim-clock','fresh-trim-gain','plan-local','plan-focus'):
                from fresh_trim_policy import fresh_class
                policy=fresh_class(ck['arch'])(np.loadtxt(BASE,delimiter=',').shape)
                if ck['arch']=='fresh-trim-gain':
                    policy.threshold=ck['threshold']
            else:policy=Policy(ck['arch'],np.loadtxt(BASE,delimiter=','))
            policy.load_state_dict(ck['state'])
            models[name]=policy.eval(),ck["forecast"],ck['arch'] in ('trim-trajectory','full-trim-ppo','preserved-trajectory','fresh-trim','fresh-trim-clock','fresh-trim-gain','plan-local','plan-focus')
        if packet=='prepare':
            prepared='ready-preserved' if getattr(models[name][0],'preserve_parent',False) else 'ready-trim' if models[name][2] else 'ready'
            print(prepared,flush=True);continue
        net,forecast,trim=models[name]
        b,p,obs,ids,rows=packet.split("|")
        obs=np.fromstring(obs,sep=",",dtype=np.int32)
        if len(obs)!=(98 if trim else 94):
            raise ValueError("Unexpected kitchen observation version")
        ids=np.fromstring(ids,sep=",",dtype=np.int16)
        x,a=pack(np.fromstring(rows,sep=",",dtype=np.float32).reshape(len(ids),44),ids)
        if episode not in history:
            history[episode]=ObservationHistory(getattr(net,'preserve_parent',False))
        state=player_state(obs,int(b),int(p),history[episode],forecast)
        with torch.inference_mode():
            z,_=net(*(torch.from_numpy(v[None]) for v in (state,x,a)))
        action=int(a[z.argmax().item()])
        if history[episode].preserve_parent and int(b) in (0,1) and obs[96]==0 and action==32:
            history[episode].first_return_used=True
        print(action,flush=True)

class Predictor:
    def __init__(self):
        cmd=[sys.executable,"-u",__file__,"predict"]
        if os.name=="nt":
            from wsl_runtime import wsl_python
            cmd = wsl_python("worker/token_native.py", "predict")
        self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding="utf-8")
        self.lock=threading.Lock()
        if self.proc.stdout.readline().strip()!="ready":
            self.close()
            raise RuntimeError("Policy predictor failed to start")
    def request(self,episode,name,line,timed=False):
        with self.lock:
            started=time.perf_counter()
            self.proc.stdin.write(f"{episode}\t{name}\t{line}\n")
            self.proc.stdin.flush()
            result=self.proc.stdout.readline().strip()
            if not result: raise RuntimeError("Policy predictor closed")
            if timed:
                action,_,virtual_wait=result.partition(';')
                return action,max(0.,(time.perf_counter()-started)*1000-float(virtual_wait or 0))
            return result
    def close(self):
        try: self.proc.stdin.close()
        except OSError: pass
        try: self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

@contextmanager
def connection(predictor, name, charge_latency=False):
    with socket.socket() as server:
        server.bind(("127.0.0.1",0))
        server.listen(1)
        server.settimeout(.5)
        secret=secrets.token_hex(24)
        finished=threading.Event()
        episode=uuid4().hex
        errors=[]
        calls=[];latencies=[]
        def service():
            try:
                while not finished.is_set():
                    try: client,_=server.accept()
                    except socket.timeout: continue
                    with client,client.makefile("rwb") as stream:
                        client.settimeout(30.)
                        if stream.readline(128).decode().strip()!=secret: continue
                        for raw in stream:
                            reply,ms=predictor.request(episode,name,raw.decode().strip(),timed=True)
                            payload=f'{reply}|{ms:.4f}' if charge_latency else reply
                            stream.write((payload+'\n').encode());stream.flush()
                            calls.append(int(reply));latencies.append(ms)
                    break
            except Exception as err:
                errors.append(err)
            finally:
                try: predictor.request(episode,name,"close")
                except (OSError,RuntimeError) as err: errors.append(err)
        thread=threading.Thread(target=service,daemon=True);thread.start()
        try:
            yield {"SUSHI_TOKEN_PORT":str(server.getsockname()[1]),"SUSHI_POLICY_SECRET":secret},calls,latencies,episode
        finally:
            finished.set()
            thread.join(35)
            if thread.is_alive(): raise RuntimeError("Player bridge did not close")
            if errors: raise errors[0]

def run_player(folder, seed, name, predictor, visible=False, audio=None, charge_latency=False, *, rng_probe=False):
    from strategy_experiment import game
    from token_rollout import BASE
    if visible and any(x in name for x in ('~clock/','~pclock/')):raise ValueError('Motor-window emulation is headless only')
    if audio is None: audio=visible
    settings={} if visible else {"SUSHI_FAST_START":"1","SUSHI_LEAN":"1","SUSHI_EVENTS":"1"}
    if rng_probe:
        settings.update(SUSHI_EVENTS="1", SUSHI_PARITY="1", SUSHI_RNG_PROBE="1")
    if name in ("teacher","stage-4"):
        return game(folder,seed,None if name=="teacher" else BASE,visible=visible,audio=audio,settings=settings)
    if charge_latency:
        if visible:raise ValueError('Latency-frame experiments use the fixed-clock headless player')
        settings['SUSHI_CHARGE_LATENCY']='1'
    prepared=predictor.request('init',name,'prepare')
    if prepared in ('ready-trim','ready-preserved'):
        settings['SUSHI_TRIM_DECISIONS']='1'
    if prepared=='ready-preserved':
        settings['SUSHI_PRESERVE_BOARD_TAPS']='1'
    with connection(predictor,name,charge_latency) as (config,actions,latencies,episode):
        row=game(folder,seed,BASE,visible=visible,audio=audio,settings=dict(config,**settings))
        if not actions: raise RuntimeError("Game completed without a model decision")
        result=dict(row,decisions=len(actions),wait=actions.count(31),continue_cut=actions.count(33))
        if not visible:result.update(bridge_ms=latencies,episode=episode,charged=charge_latency)
        return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("predict","watch","evaluate"))
    p.add_argument("models",nargs="*")
    p.add_argument("--count",type=int,default=1)
    p.add_argument("--seed",type=int,default=1910000)
    p.add_argument('--charge-latency',action='store_true')
    p.add_argument('--resume',action='store_true');p.add_argument('--deadline',type=float,default=float('inf'))
    p.add_argument("--output",default="native")
    args=p.parse_args()
    if args.mode=="predict":
        predict()
    else:
        from watch import working_player
        from experiment import save
        folder=working_player()
        runner=Predictor() if any(n not in ("teacher","stage-4") for n in args.models) else None
        def execute(job):
            if time.time()+155>=args.deadline:raise TimeoutError('Insufficient time budget for a new headless episode')
            seed,name=job
            row=run_player(folder,seed,name,runner,args.mode=="watch",charge_latency=args.charge_latency)
            if args.mode=="evaluate":
                log=(ROOT/row["path"]/"player.log").read_text(encoding="utf-8",errors="replace").splitlines()
                events=[line[12:].split("|",3) for line in log if line.startswith("SUSHI event ")]
                if not events or not row["served"]: raise RuntimeError("Missing evaluation telemetry")
                decisions=[(int(a),int(x.split(",",1)[0])/1000) for a,_,x,_ in events]+[(-1,0.)]
                streak=wait=trap=0.; long_waits=0
                for event,((a,t),(_,next_t)) in zip(events,zip(decisions,decisions[1:])):
                    if a==31:
                        delta=max(0.,t-next_t);wait+=delta
                        if event[1]=='31' and '-1' not in event[2].split(',')[32:42]:trap+=delta
                        long_waits+=streak<2<=streak+delta;streak+=delta
                    else: streak=0.
                row.update(wait_s=wait,long_waits=long_waits,trap_s=trap)
                first_cuts=[line.split()[-1].split('|') for line in log if line.startswith('SUSHI first-cut ')]
                if first_cuts:
                    row.update(before_first_decisions=len(first_cuts),
                               fresh_return=sum(fresh=='True' and a=='32' for _,fresh,_,a in first_cuts),
                               reentry_return=sum(fresh=='False' and a=='32' for _,fresh,_,a in first_cuts))
            return dict(row,model=name)
        try:
            jobs=[(s,n) for s in range(args.seed,args.seed+args.count) for n in args.models]
            output=RUN/(args.output+'.json')
            rows=json.loads(output.read_text()) if args.resume and output.exists() else []
            done={(r['seed'],r['model']) for r in rows}
            if not done.issubset(jobs) or any(bool(r.get('charged'))!=args.charge_latency for r in rows):
                raise ValueError('Incompatible evaluation records')
            jobs=[job for job in jobs if job not in done]
            def record(row):
                rows.append(row)
                save(RUN/(args.output+".json"),rows)
                print(row["model"],row["seed"],row["score"],flush=True)
            if args.mode=="watch":
                from trial import EpisodeStopped
                for job in jobs:
                    try: record(execute(job))
                    except EpisodeStopped: break
            else:
                with ThreadPoolExecutor(4) as pool:
                    for row in pool.map(execute,jobs): record(row)
        finally:
            if runner is not None: runner.close()
