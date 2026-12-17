"""Online planning on a shadow state reconstructed from already received player decisions."""
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, TimeoutError as FutureTimeout
import multiprocessing
from pathlib import Path
import numpy as np
from planning_env import END_FRAME,REMAINING,PlanningEnv
from planning_eval import given,raw,tickets
from token_state import ObservationHistory,player_state

def time_frame(remaining_ms):
    f=min(END_FRAME,int(np.searchsorted(-REMAINING,-remaining_ms/1000.)))
    return min((max(0,f-1),f),key=lambda i:abs(float(REMAINING[i])*1000-remaining_ms))

class Shadow:
    def __init__(self):
        self.e=None
        self.history=ObservationHistory();self.reasons=Counter()
        self.max_error=self.observations=self.valid=self.reanchors=0
        self.broken=False
        self.clock_updates=0;self.previous_compute_frames=0;self.last_public_offset=None
        self.no_order_draw=False

    def synchronize_clock(self,frame):
        e=self.e;delta=frame-e.frame
        if not delta:return
        # The previous motor command has just finished in the player. Retain the
        # estimated intervals still outstanding while rebasing on this observed instant.
        e._queue=[(t+delta,phase,seq,kind,arg) for t,phase,seq,kind,arg in e._queue]
        for field in ("due_frame","usable_frame"):
            times=getattr(e,field)
            setattr(e,field,[v+delta if v is not None and v>0 else v for v in times])
        for field in ("rice_empty_frame","board_ready_frame","cut_frame","blocked_until_frame","last_key_frame"):
            v=getattr(e,field)
            if v is not None and v>0:setattr(e,field,v+delta)
        e.frame=frame;self.clock_updates+=1

    def align(self,obs,board,target,ids):
        order=tickets(obs);placed=given(obs);stock=raw(obs);frame=time_frame(int(obs[0]))
        refill=list(map(bool,list(obs[19:32:2])+[obs[9],obs[11]]))
        if self.e is None:
            if any(t is None for t in order):return False
            self.e=PlanningEnv();self.e.reset(0,initial=order)
        e=self.e
        # The player leaves a depleted/full cutting board without calling the policy.
        if not self.broken and ids[0]!=32 and e.actions()==[32]:e.step(32)
        # Re-anchor only at a quiescent inventory screen: all orders open, no
        # outstanding credits/close events (current observed score also checked).
        if self.broken and board<0 and not any(refill) and all(stock) and all(order) and all(len(x)<3 for x in placed):
            if (int(obs[1])-70*sum(map(len,placed)))%310==0:
                e.reset(0,initial=order)
                e.frame=frame;e.stock=stock.copy();e.given=placed
                e.fillets=list(obs[32:42]);e.points=int(obs[1])
                e.raw_cursor,e.tray_cursor,e.plate_cursor=map(int,obs[3:6]);self.broken=False;self.reanchors+=1
        for p in range(4):
            if order[p] is not None and e.orders[p] is not None:e.orders[p]=order[p]
        error=abs(e.frame-frame);self.observations+=1;self.max_error=max(self.max_error,error)
        conditions=dict(sequence=not self.broken,time=error<=4,score=e.points==int(obs[1]),stock=e.stock==stock,
                        refill=e.refilling==refill,tray=list(obs[32:42])==e.fillets,orders=e.orders==order,
                        placed=e.given==placed,board=e.board==board,target=e.intent==(None if target<0 else target),
                        cursor=list(map(int,obs[3:6]))==[e.raw_cursor,e.tray_cursor,e.plate_cursor],
                        legal=list(ids)==e.actions())
        public_match=all(v for k,v in conditions.items() if k!='time')
        offset=frame-e.frame
        repeated=public_match and self.last_public_offset is not None and abs(offset-self.last_public_offset)<=3
        if public_match and (error<=10+self.previous_compute_frames or (repeated and error<=30)):
            self.synchronize_clock(frame);conditions['time']=True;offset=0
        self.last_public_offset=offset if public_match else None
        valid=all(conditions.values());self.valid+=valid
        self.reasons.update(k for k,v in conditions.items() if not v)
        return valid

    def advance(self,action):
        self.no_order_draw=False
        if self.broken or self.e is None:return
        if action in self.e.actions():
            before=self.e.rng.draws;self.e.step(action)
            self.no_order_draw=self.e.rng.draws==before
        else:self.broken=True

_BACKGROUND=None

def prepare_background(name):
    global _BACKGROUND
    _BACKGROUND=LiveSearch(name)

def background_ready():
    return _BACKGROUND is not None

def background_plan(position,slot):
    return _BACKGROUND.plan_next(position,slot)

class LiveSearch:
    def __init__(self,name):
        from search_core import Inference,TOKEN_RUN,torch
        from search_eval import PRESETS
        from search_planner import Planner
        preset,model=name.removeprefix("@plan/").split("/",1)
        self.separate=preset.endswith(('~process','~pclock'))
        self.virtual_clock=preset.endswith(('~clock','~pclock'))
        self.prefetch=self.separate or self.virtual_clock or preset.endswith('~ahead')
        if self.prefetch:preset=preset.rsplit('~',1)[0]
        self.virtual_wait=0.
        method,_,device=preset.partition('+');device=device or 'cpu'
        if device not in ('cpu','cuda','jitcpu','jitcuda'):raise ValueError('Unsupported planner device')
        self.net=Inference(TOKEN_RUN/model,device=device.removeprefix('jit'));self.cfg=PRESETS[method]
        if device.startswith('jit'):
            st=torch.zeros(4,14,40,device=self.net.device);a=torch.zeros(4,16,dtype=torch.int16,device=self.net.device)
            with torch.inference_mode():
                fast=torch.jit.freeze(torch.jit.trace(self.net.net,(st,self.net.zero,a),check_trace=False))
                for n in (1,4):
                    inp=(st[:n],self.net.zero,a[:n]);z,v=self.net.net(*inp);other,val=fast(*inp)
                    torch.testing.assert_close(other,z,atol=.0002,rtol=.00002);torch.testing.assert_close(val,v)
            self.net.net=fast
        self.episodes={};self.planners={}
        self.pending={};self.ahead_stats={}
        if self.separate:
            if device!='cpu':raise ValueError('Process-prefetch uses a separate CPU inference worker')
            self.executor=ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn'),
                initializer=prepare_background,initargs=('@plan/'+preset+'/'+model,))
            warm=[self.executor.submit(background_ready) for _ in range(2)]
            if not all(f.result() for f in warm):raise RuntimeError('Background planner failed to start')
        elif self.prefetch:self.executor=ThreadPoolExecutor(max_workers=4,thread_name_prefix='numeric-lookahead')
        from search_prefix import PrefixPlanner
        self.make_planner=lambda:(PrefixPlanner if self.cfg.method=='mc' else Planner)(self.net,self.cfg)

    @staticmethod
    def signature(e):
        return (e.points,tuple(e.stock),tuple(e.fillets),tuple(e.orders),tuple(map(tuple,e.given)),
                tuple(e.refilling),e.board,e.intent,e.raw_cursor,e.tray_cursor,e.plate_cursor,tuple(e.actions()))

    def slot(self,frame):
        cfg=self.cfg;start=END_FRAME-cfg.closing*60 if cfg.closing else 0
        progress=(frame-start)*cfg.slots/(END_FRAME-start)
        return progress,min(cfg.slots-1,int(np.floor(progress)))

    def eligible(self,state,ids,z,progress,slot):
        from search_gate import eligible
        n=int((ids>=0).sum())
        if progress<0 or n<2 or not eligible(self.cfg.gate,state,ids,z):return False
        hi=np.partition(z[:n],-2)[-2:]
        return hi.max()-hi.min()<=self.cfg.margin or (self.cfg.force_slot and progress-slot>=.60)

    def plan_next(self,position,slot):
        st,ids,z,v=self.net.observe([position]);progress,newslot=self.slot(position.env.frame)
        if newslot!=slot or not self.eligible(st[0],ids[0],z[0],progress,slot):return None
        plan=self.make_planner()
        choice=plan.choose([(0,position,st[0],ids[0],z[0],float(v[0]))],
                           [np.random.default_rng(np.random.SeedSequence([707993,slot]))])[0]
        return choice,plan.stats(),time.perf_counter()

    def consume(self,episode,sh,ids,slot,frame,eligible,choice):
        current=self.pending.get(episode);stats=self.ahead_stats[episode]
        if current is None:return choice,False
        future,sig,expected_slot,predicted_frame,origin,submitted=current
        matched=eligible and slot==expected_slot and abs(frame-predicted_frame)<=4 and self.signature(sh.e)==sig
        if self.virtual_clock and matched and not future.done():
            # The accelerated game reaches the next input early. Allow only the time
            # a 60-Hz real-time player would have had while the previous command ran.
            until=submitted+max(0,frame-origin-1)/60.
            t=time.perf_counter()
            if t<until:
                try:future.result(timeout=until-t)
                except FutureTimeout:pass
                self.virtual_wait=time.perf_counter()-t
                stats['accelerated_clock_wait_s']+=self.virtual_wait
                if time.perf_counter()>until:matched=False
                elif future.done():stats['completed_within_motor_window']+=1
        # A late plan is discarded. A foreground input never waits for a simulation.
        if not future.done():
            stats['not_ready']+=1
            if future.cancel():self.pending.pop(episode,None)
            return choice,False
        self.pending.pop(episode,None);result=future.result()
        if result is None:return choice,False
        act,work,finished=result
        if self.virtual_clock and finished-submitted>max(0,frame-origin-1)/60.:matched=False
        for field in ('queries','branches','decisions','seconds','changed'):
            stats[field]+=work[field]
        if matched and act in ids:
            stats['used']+=1;stats['used_changes']+=int(act!=choice);return act,True
        stats['unmatched']+=1
        return choice,False

    def schedule(self,episode,sh,slot,origin):
        from search_core import Position
        e=sh.e
        if episode in self.pending or sh.broken or not sh.no_order_draw or e is None or e.frame>=END_FRAME:return
        progress,next_slot=self.slot(e.frame)
        if progress<0 or next_slot<=slot or len(e.actions())<2:return
        # Only already observed tickets may enter the predicted root. Search futures
        # start at that hypothetical decision and never inherit a player's order RNG.
        pos=Position(e,sh.history).fork(0)
        submitted=time.perf_counter()
        task=background_plan if self.separate else self.plan_next
        self.pending[episode]=(self.executor.submit(task,pos,next_slot),self.signature(e),next_slot,e.frame,origin,submitted)
        self.ahead_stats[episode]['scheduled']+=1

    def step(self,episode,board,target,obs,ids,rows):
        from search_core import Position
        if episode not in self.episodes:
            self.episodes[episode]=(Shadow(),-1);self.planners[episode]=self.make_planner()
            if self.prefetch:self.ahead_stats[episode]=Counter()
        sh,slot=self.episodes[episode]
        self.virtual_wait=0.;started=time.perf_counter();valid=sh.align(obs,board,target,list(ids[ids>=0]))
        state=player_state(obs,board,target,sh.history,False)
        z,v=self.net.arrays(state[None],ids[None]);z=z[0];choice=ids[z.argmax()]
        frame=time_frame(int(obs[0]));progress,newslot=self.slot(frame)
        allowed=valid and newslot>slot and self.eligible(state,ids,z,progress,newslot)
        if self.prefetch:
            choice,used=self.consume(episode,sh,ids,newslot,frame,allowed,choice)
            if used:slot=newslot
        elif allowed:
            root=(0,Position(sh.e,sh.history),state,ids,z,float(v[0]))
            rng=np.random.default_rng(np.random.SeedSequence([707993,newslot]))
            choice=self.planners[episode].choose([root],[rng])[0];slot=newslot
        sh.previous_compute_frames=int(np.ceil((time.perf_counter()-started-self.virtual_wait)*60))
        sh.advance(int(choice));self.episodes[episode]=(sh,slot)
        if self.prefetch and valid:self.schedule(episode,sh,slot,frame)
        return int(choice)

    def close(self,episode):
        from search_core import RUN,publish
        pair=self.episodes.pop(episode,None)
        if pair:
            sh,_=pair
            pending=self.pending.pop(episode,None)
            extra=self.ahead_stats.pop(episode,{})
            if pending and not pending[0].cancel():
                completed=pending[0].result()
                if completed is not None:
                    for field in ('queries','branches','decisions','seconds','changed'):extra[field]+=completed[1][field]
                    extra['discarded_at_end']+=1
            publish(RUN/"live-telemetry"/(episode+".json"),dict(observations=sh.observations,valid=sh.valid,
                    max_frame_error=sh.max_error,clock_updates=sh.clock_updates,reanchors=sh.reanchors,reasons=sh.reasons,prefetch=extra,planner=self.planners.pop(episode).stats()))

def replay():
    from search_core import RUN,TOKEN_RUN,publish
    from planning_eval import ROOT
    rows=json.loads((TOKEN_RUN/"native-final24.json").read_text())
    reports=[]
    for r in rows:
        if r["model"]!="raw-observation-scale/best.pt":continue
        sh=Shadow();f=-1;t=-1;closing=closing_valid=0
        for line in (ROOT/r["path"].replace("\\","/")/"player.log").read_text(errors="replace").splitlines():
            if not line.startswith("SUSHI event "):continue
            action,opts,state,_=line[12:].split("|");ids=list(map(int,opts.split(",")))
            obs=np.fromstring(state,sep=",",dtype=np.int32)
            board=f if ids[0]==32 else -1;target=t if board>=0 else -1
            active=sh.align(obs,board,target,ids)
            if obs[0]<=32000:closing+=1;closing_valid+=active
            a=int(action);sh.advance(a)
            if a<28:f=a//4;t=a%4
            elif 28<=a<31:f=a-28;t=-1
        reports.append(dict(seed=r["seed"],valid=sh.valid,total=sh.observations,closing=closing,closing_valid=closing_valid,
                            reasons=sh.reasons,max_frame_error=sh.max_error,reanchors=sh.reanchors))
    publish(RUN/"shadow-replay.json",reports)
    print({k:sum(r[k] for r in reports) for k in ("total","valid","closing","closing_valid","reanchors")})

if __name__=="__main__":replay()
