"""First-cut timing, independent slab state, cancellation, and parent parity."""
import argparse
from planning_env import CAP, END_FRAME, PlanningEnv, scene_duration_extra


def boundaries():
    for fish in range(2):
        e = PlanningEnv(trim_decisions=True)
        e.reset(17,initial=[(fish,3,4)]*4)
        e.step(fish*4)
        assert e.actions()==[32,33] and e.visit_trim and e.visit_cuts==0
        assert e.stock[fish]==CAP[fish] and e.fillets.count(-1)==10
        snapshot = e.clone()
        frame = e.frame
        e.step(32)
        assert e.frame==frame+12 and e.board==-1 and e.intent is None
        assert e.points==e.deliveries==0 and e.stock[7]==CAP[7] and e.trimmed[fish]
        at = e.frame
        e.step(28+fish)
        entry = 15 if e.legacy else 14 + scene_duration_extra(e.scene_start_frame, at, 12)
        assert e.frame-at==entry and not e.visit_trim and e.visit_cuts==0
        e.step(33)
        assert e.visit_cuts==1 and e.fillets.count(fish)==1
        assert snapshot.stock[fish]==CAP[fish] and snapshot.fillets.count(-1)==10
        # Consume the remainder, allow replenishment, then enter the new slab.
        while e.board>=0:
            e.step(33)
        e._advance_to(e.due_frame[fish]+20)
        e.fillets[0]=-1
        at=e.frame
        e.step(28+fish)
        entry = 51 if e.legacy else 51 + scene_duration_extra(e.scene_start_frame, at, 12)
        assert e.visit_trim and e.frame-at==entry and e.stock[fish]==CAP[fish]
    old = PlanningEnv()
    new = PlanningEnv(trim_decisions=True)
    for fish in (0,1,2):
        old.reset(22);new.reset(22)
        old.step(28+fish);new.step(28+fish)
        if fish<2:
            new.step(33)
        assert new.frame==old.frame and new.fillets==old.fillets
        assert new.stock==old.stock and new.board_ready_frame==old.board_ready_frame
    # The lock ends at tick 65, on a confirm tap. The slice appears 32 ticks later.
    for lock,expected in ((False,85),(True,98 if new.legacy else 97)):
        for split in (False,True):
            env=PlanningEnv(trim_decisions=split,first_cut_input_lock=lock)
            env.stock[5]=0
            env.refilling[5]=True
            env.usable_frame[5]=47
            env._schedule(47,'refill',5)
            env.step(28)
            if split:
                env.step(33)
            assert env.frame==expected,(lock,split,env.frame)
    print('First entry, return, revisit, delivery cancellation, refill, clone and timing checks passed.')


def trace(seed):
    from train_trim import choose, model, start
    net = model()
    old,new=start(seed,False),start(seed)
    for step in range(1000):
        a,b = choose(net,[old,new],'parent')
        if a!=b:
            print('First action difference',step,'frame',old.env.frame,new.env.frame,'actions',a,b,
                  'history',old.history.since,new.history.since)
            return
        old.env.step(a);new.env.step(b)
        if new.env.first_cut_ticks is not None:
            new.observe()
            new.env.step(33)
        if old.env.frame!=new.env.frame:
            print('First timing difference',step,'action',a,'frames',old.env.frame,new.env.frame,
                  'input lock end',new.env.blocked_until_frame)
            return
        if old.env.frame==END_FRAME:
            print('Matched terminal',old.env.points,new.env.points)
            return


def preserved_policy_checks():
    import numpy as np
    import torch
    from preserved_policy import PreservedPolicy
    from token_policy import Policy
    from token_rollout import BASE
    from token_state import simulation_state,ObservationHistory,pack
    from full_trim_ppo import PARENT
    w=np.loadtxt(BASE,delimiter=',')
    parent=Policy('transformer',w)
    parent.load_state_dict(torch.load(PARENT,map_location='cpu')['state'])
    test=PreservedPolicy(w,'once',0.,0.)
    test.load_state_dict(parent.state_dict(),strict=False)
    test.board_gain.mean.fill_(1.)
    e=PlanningEnv(trim_decisions=True)
    h=ObservationHistory(True)
    def predict():
        state=simulation_state(e,h,False)
        ids,rows=e.candidates(44)
        x,a=pack(rows,ids)
        s,x,a=[torch.from_numpy(v[None]) for v in (state,x,a)]
        z,_=test(s,x,a)
        if e.first_cut_ticks is None:
            s[:,0,37]=0
            s[:,:,38:]=0
            torch.testing.assert_close(z,parent(s,x,a)[0],rtol=0,atol=0)
        return int(a[0,z.argmax()])
    with torch.no_grad():
        predict()
        e.step(28)
        assert predict()==32
        e.step(32)
        predict()
        e.step(28)
        assert predict()==33
    print('Positive residual, one-change memory, and exact common logits verified.')


def native(seed,path,output='trim-v1/native-boundaries.json'):
    from token_native import Predictor, run_player
    from watch import working_player
    from planning_eval import raw
    from experiment import save, ROOT
    predictor = Predictor()
    pending = None
    verified = []

    class Probe:
        def request(self,episode,name,line,timed=False):
            nonlocal pending
            answer=predictor.request(episode,name,line,timed=timed)
            if not timed:
                return answer
            board,target,observation,actions,_=line.split('|')
            b,p=int(board),int(target)
            obs=list(map(int,observation.split(',')))
            if pending is not None:
                fish,stock,tray,plate=pending
                assert b==-1 and p==-1 and raw(obs)[fish]==stock
                assert obs[32:42]==tray and obs[94+fish]==1
                verified.append(dict(fish=fish,stock=stock,cancelled_plate=plate))
                pending=None
            if b in (0,1) and p>=0 and not any(r['fish']==b for r in verified) and obs[96:]==[0,1]:
                assert actions=='32,33' and obs[94+b]==1
                pending=b,raw(obs)[b],obs[32:42],p
                return '32',answer[1]
            if b<0 and len(verified)<2:
                legal=list(map(int,actions.split(',')))
                for f in range(2):
                    if not obs[94+f] and not any(r['fish']==f for r in verified):
                        target=next((a for a in legal if a<28 and a//4==f),None)
                        if target is not None:
                            return str(target),answer[1]
            return answer

    try:
        row=run_player(working_player(),seed,path,Probe())
        assert pending is None and len(verified)==2,(seed,verified)
        dest=ROOT/'results'/output
        save(dest,dict(seed=seed,verified=verified,score=row['score'],wrong=row['incorrect'],model=path))
        print('Native first-cut cancellation verified',verified)
    finally:
        predictor.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--trace',type=int)
    parser.add_argument('--preserved-policy',action='store_true')
    parser.add_argument('--native',type=int)
    parser.add_argument('--model',default='../trim-v1/calibrated/best.pt')
    parser.add_argument('--output',default='trim-v1/native-boundaries.json')
    args=parser.parse_args()
    boundaries()
    if args.preserved_policy:
        preserved_policy_checks()
    if args.trace is not None:
        trace(args.trace)
    if args.native is not None:
        native(args.native,args.model,args.output)
