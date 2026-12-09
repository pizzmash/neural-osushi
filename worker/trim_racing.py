"""Seed-paired two-stage search in the expanded cutting-board action space."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import time

import numpy as np

from offline_eval import freeze, read
from planning_env import END_FRAME, OUT, PlanningEnv
from search_core import Position, digest, option_indices, publish
from search_eval import PRESETS
from search_prefix import CountedRandom
from search_report import pair, stats
from token_state import ObservationHistory
from train_trim import HASH, PARENT
from trajectory_racing import SearchInference


DEST = OUT / 'trim-racing'
CFG = PRESETS['racing']
ARMS = ('legacy', 'board', 'joint')
SALT = 624195
SEEDS = {'pilot': (61400000, 4), 'test': (61700000, 96)}


class Parent(SearchInference):
    def arrays(self, states, rows, ids):
        states[:, :, 38:] = 0
        states[:, 0, 37] = 0
        return super().arrays(states, rows, ids)


@dataclass(frozen=True)
class Plan:
    action: int
    leave: bool = False


def apply_plan(p, plan):
    """One ordinary decision interval, even if a first-cut boundary occurs inside it."""
    p.env.step(plan.action)
    if p.env.frame < END_FRAME and p.env.first_cut_ticks is not None:
        # The inherited actor's history is unchanged at this extra observation.
        p.env.step(32 if plan.leave else 33)


@dataclass
class Branch:
    pos: Position
    # One PRNG per future. Share a prefix only while it consumes zero random draws.
    draws: list

    def advance(self, plan):
        if len(self.draws) == 1:
            apply_plan(self.pos, plan)
            return [self]
        first = self.draws[0][1]
        before = first.draws
        child = self.pos.with_rng(first)
        apply_plan(child, plan)
        if first.draws == before:
            return [Branch(child, self.draws)]
        children = [Branch(child, self.draws[:1])]
        for column, rng in self.draws[1:]:
            child = self.pos.with_rng(rng)
            apply_plan(child, plan)
            children.append(Branch(child, [(column, rng)]))
        return children


def sample(net, tasks, horizon):
    """A task consists of a position, candidate plans and one common array of futures."""
    tables = [np.empty((len(plans), len(futures))) for _, plans, futures in tasks]
    active = []
    for index, (p, plans, futures) in enumerate(tasks):
        for row, plan in enumerate(plans):
            draws = [(i, CountedRandom(int(seed))) for i, seed in enumerate(futures)]
            root = Branch(p.with_rng(draws[0][1]), draws)
            active.extend((index, row, b) for b in root.advance(plan))
    for depth in range(horizon + 1):
        live = []
        for index, row, b in active:
            if b.pos.env.frame < END_FRAME:
                live.append((index, row, b))
            else:
                for column, _ in b.draws:
                    tables[index][row, column] = b.pos.env.points
        if not live:
            break
        _, ids, logits, values = net.observe([b.pos for _, _, b in live])
        if depth == horizon:
            if horizon>=800:
                raise RuntimeError('Expected a terminal score for every rollout')
            for (index, row, b), value in zip(live, values):
                for column, _ in b.draws:
                    tables[index][row, column] = b.pos.env.points + float(value)
            break
        active = []
        for (index, row, b), act in zip(live, ids[np.arange(len(live)), logits.argmax(1)]):
            active.extend((index, row, child) for child in b.advance(Plan(int(act))))
    return tables


def gains(scores, reference=0):
    delta = scores - scores[reference]
    return delta.mean(1) - .45 * delta.std(1, ddof=1) / np.sqrt(scores.shape[1])


@dataclass
class Request:
    position: Position
    normal: list
    extras: list
    rng: np.random.Generator
    first: bool
    arms: list = field(default_factory=list)


def search(net, requests):
    # The legacy finalists always retain their own slots. Extra branches cannot
    # displace an old move during screening or change its random futures.
    screen_tasks = []
    for req in requests:
        futures = req.rng.integers(1, 2**62, size=CFG.screen_draws)
        screen_tasks.append((req.position, req.normal + req.extras, futures))
    screens = sample(net, screen_tasks, CFG.screen_horizon)
    finals = []
    for req, screen in zip(requests, screens):
        g = gains(screen)
        n = len(req.normal)
        if req.first:
            normal = [0]
            extra = [1] if g[1] > 0 else []
        else:
            normal = [0] + (1 + np.argsort(-g[1:n], kind='stable')[:CFG.width-1]).tolist()
            extra = [n + int(np.argmax(g[n:]))] if req.extras else []
        cols = normal + extra
        finals.append((normal, extra, cols))
    pending = []
    indices = []
    for i, (req, (_, extra, cols)) in enumerate(zip(requests, finals)):
        if req.first and not extra:
            continue
        plans = req.normal + req.extras
        pending.append((req.position, [plans[k] for k in cols],
                        req.rng.integers(1, 2**62, size=CFG.draws)))
        indices.append(i)
    confirmed = dict(zip(indices, sample(net, pending, CFG.horizon)))
    result = []
    for i, (req, (normal, extra, cols)) in enumerate(zip(requests, finals)):
        plans = req.normal + req.extras
        final = confirmed.get(i)
        pick = challenger = 0
        if final is not None:
            g = gains(final)
            best = int(np.argmax(g[:len(normal)]))
            pick = best if g[best] > CFG.minimum_gain else 0
            challenger = pick
            if extra and gains(final, pick)[-1] > CFG.minimum_gain:
                challenger = len(cols)-1
        work = (len(plans)*CFG.screen_draws, len(cols)*CFG.draws if final is not None else 0)
        base_work = (len(req.normal)*CFG.screen_draws+len(normal)*CFG.draws) if not req.first else 0
        result.append((plans[cols[pick]], plans[cols[challenger]], sum(work), base_work))
    return result


@dataclass
class Episode:
    seed: int
    arm: str
    p: Position
    slot: int = -1
    planned_leave: bool = False
    path: bytes = b''
    count: Counter = field(default_factory=Counter)

    def take(self, plan):
        env = self.p.env
        extra = env.first_cut_ticks is not None
        if extra:
            if plan.action == 32:
                self.count['fresh_returns' if env.visit_trim else 'revisit_returns'] += 1
                self.count['cancel_service'] += int(env.intent is not None)
            self.count['planned_kept'] += int(self.planned_leave and plan.action == 32)
            self.count['planned_reversed'] += int(self.planned_leave and plan.action == 33)
            self.planned_leave = False
        else:
            self.planned_leave = plan.leave
            self.count['planned_entries'] += int(plan.leave)
        self.path += bytes([plan.action])
        env.step(plan.action)


def run(net, seeds, arms=ARMS, archive=None, trace=None):
    if archive is not None and tuple(arms)!=('legacy',):
        raise ValueError('Archive replay only supports the original action space')
    episodes = []
    for seed in seeds:
        for arm in arms:
            env = PlanningEnv(trim_decisions=archive is None, first_cut_input_lock=archive is None)
            env.reset(seed)
            episodes.append(Episode(seed, arm, Position(env, ObservationHistory(True))))
    search_seconds = 0.
    physical_branches = 0
    while any(game.p.env.frame < END_FRAME for game in episodes):
        waiting = {}
        live = [game for game in episodes if game.p.env.frame < END_FRAME]
        while live:
            common = [game for game in live if game.p.env.first_cut_ticks is None]
            if common:
                _, ids, logits, _ = net.observe([game.p for game in common])
                menu = iter(zip(ids, logits))
            nxt = []
            for game in live:
                e = game.p.env
                extra = e.first_cut_ticks is not None
                if extra:
                    if game.arm == 'legacy':
                        game.take(Plan(33))
                        if e.frame < END_FRAME:
                            nxt.append(game)
                        continue
                    kind = 2 if game.planned_leave else 1
                    stamp = e.frame
                    incumbent = 32 if game.planned_leave else 33
                    alternative = 33 if incumbent == 32 else 32
                    normal, extras = [Plan(incumbent)], [Plan(alternative)]
                else:
                    a, z = next(menu)
                    legal = int((a >= 0).sum())
                    progress = e.frame*CFG.slots/END_FRAME
                    stamp = min(CFG.slots-1, int(progress))
                    ranks = option_indices(a, z, None, CFG.screen_width, False)
                    if (stamp <= game.slot or legal < 2 or
                            (z[ranks[0]]-z[ranks[1]] > CFG.margin and progress-stamp < .60)):
                        game.take(Plan(int(a[ranks[0]])))
                        if e.frame < END_FRAME:
                            nxt.append(game)
                        continue
                    kind = 0
                    game.slot = stamp
                    normal = [Plan(int(a[k])) for k in ranks]
                    extras = [Plan(28+f, True) for f in (0,1)
                              if not e.trimmed[f] and (a == 28+f).any()] if game.arm == 'joint' else []
                # Histories are shared only with identical seed and complete action prefix.
                key = (game.seed, game.path, kind)
                if key not in waiting:
                    domain=([SALT, game.seed, stamp, kind] if archive is None else
                            [archive['salt'],game.seed-archive['first'],stamp])
                    rng = np.random.default_rng(np.random.SeedSequence(domain))
                    waiting[key] = Request(game.p, normal, extras, rng, extra)
                elif extras:
                    waiting[key].extras = extras
                waiting[key].arms.append(game)
            live = nxt
        requests = list(waiting.values())
        before = time.perf_counter()
        for req, (base, improved, branches, base_work) in zip(requests, search(net, requests)):
            physical_branches += branches
            for game in req.arms:
                augmented = req.first or game.arm == 'joint'
                game.count['branches'] += branches if augmented else base_work
                game.count['board_queries' if req.first else 'ordinary_queries'] += 1
                if game.arm == 'joint' and not req.first and req.extras:
                    game.count['prep_menus'] += 1
                    game.count['prep_plans_screened'] += len(req.extras)
                    game.count['entry_action_changed'] += int(improved.action != base.action)
                chosen = improved if augmented else base
                env = game.p.env
                if trace is not None and (chosen.leave or (req.first and (chosen.action==32 or game.planned_leave))):
                    trace.append(dict(seed=game.seed,arm=game.arm,frame=env.frame,score=env.points,
                            first_cut=req.first,fresh=env.visit_trim if req.first else True,
                            fish=env.board if req.first else chosen.action-28,rice=env.stock[7],
                            rice_refilling=env.refilling[7],intent=env.intent,legacy_or_incumbent=base.action,
                            selected=chosen.action,planned_at_menu=chosen.leave or game.planned_leave))
                game.take(chosen)
        search_seconds += time.perf_counter() - before
    rows = {arm: [dict(seed=g.seed,score=g.p.env.points,wrong=g.p.env.wrong,**g.count)
                  for g in episodes if g.arm==arm] for arm in arms}
    return rows, dict(search_seconds=search_seconds, shared_branches=physical_branches)


def protocol():
    if digest(PARENT) != HASH:
        raise ValueError('trajectory checkpoint changed')
    return dict(checkpoint=HASH, preset=asdict(CFG), seeds=SEEDS, salt=SALT,
                arms=ARMS, clock='expanded with refill input locks and preserved parent history',
                primary='joint minus legacy; board only is a diagnostic ablation',
                menu='extra fresh prep+leave plans, best one confirmed against old racing choice',
                board='reconsider both actions using independent draws; incumbent is menu plan or cut',
                horizon='ordinary decisions; deterministic first cut folded into rollouts',
                ci='paired bootstrap of complete games, 10000 repetitions')


def check(net):
    from search_planner import Planner
    from trim_parity_audit import physical

    # The original planner on an unsplit clock-matched game is an independent
    # reference for candidate ranking, draw sharing, cutoff and the final move.
    roots, requests, snapshots = [], [], []
    for i in range(8):
        seed = 61300000+i
        old, new = [Position(PlanningEnv(trim_decisions=split,first_cut_input_lock=True),
                             ObservationHistory(split)) for split in (False, True)]
        for p in (old,new):
            p.env.reset(seed)
        for _ in range(i*4):
            _, a, z, _ = net.observe([old,new])
            assert np.array_equal(a[0],a[1]) and z[0].argmax()==z[1].argmax()
            act=int(a[0,z[0].argmax()])
            apply_plan(old,Plan(act))
            apply_plan(new,Plan(act))
        s, a, z, v = net.observe([old,new])
        np.testing.assert_array_equal(z[0],z[1])
        normal=[Plan(int(a[1,k])) for k in option_indices(a[1],z[1],None,CFG.screen_width,False)]
        extra=[Plan(28+f,True) for f in (0,1) if not new.env.trimmed[f] and 28+f in a[1]]
        roots.append((i,old,s[0],a[0],z[0],v[0]))
        requests.append(Request(new,normal,extra,np.random.default_rng(i+90021),False))
        snapshots.append((new.env.rng.getstate(),new.env.frame,new.env.points))
    expected=Planner(net,CFG).choose(roots,[np.random.default_rng(i+90021) for i in range(len(roots))])
    tested=search(net,requests)
    assert [row[0].action for row in tested]==expected
    # Check the shared-prefix optimisation against independently materialized
    # RNGs, including augmented branches that leave before cutting a fillet.
    futures=np.array([17,31,53,79])
    plans=requests[0].normal[:3]+requests[0].extras
    task=(requests[0].position,plans,futures)
    grouped=sample(net,[task],32)[0]
    individual=sample(net,[(task[0],plans,[seed]) for seed in futures],32)
    error=float(np.max(np.abs(grouped-np.column_stack([v[:,0] for v in individual]))))
    assert error<.02,error
    for req,snapshot in zip(requests,snapshots):
        assert (req.position.env.rng.getstate(),req.position.env.frame,req.position.env.points)==snapshot
    # Hidden RNG changes cannot affect a search decision on the same public state.
    req=requests[0]
    altered=req.position.fork(12345678)
    assert physical(altered.env)[:-1]==physical(req.position.env)[:-1]
    changed=search(net,[Request(altered,req.normal,req.extras,np.random.default_rng(90021),False)])[0]
    assert changed[:2]==tested[0][:2]
    publish(DEST/'checks.json',dict(legacy_choices=len(expected),matched=expected,
            shared_prefix_error_points=error,root_rng_unchanged=len(requests),hidden_rng_invariant=True))


def diagnose(net):
    """Independent local diagnostic on the eight previously reported decision points."""
    from search_report import interval
    references=read(OUT/'preserved-trim/one-change/replication.json')['rows']
    tasks, summary = [], []
    for ref in references:
        seed,frame=ref['seed'],ref['frame']
        env=PlanningEnv(trim_decisions=True,first_cut_input_lock=True)
        env.reset(seed)
        position=Position(env,ObservationHistory(True))
        before_entry=None
        while env.frame<frame:
            if env.first_cut_ticks is not None:
                env.step(33)
            else:
                _,a,z,_=net.observe([position])
                action=int(a[0,z[0].argmax()])
                before_entry=position.fork(0)
                env.step(action)
        assert (env.frame,env.board,env.stock[7],env.first_cut_ticks is not None,
                env.visit_trim,env.intent)==(frame,ref['fish'],ref['rice'],True,ref['fresh'],ref['intent'])
        rng=np.random.default_rng(np.random.SeedSequence([SALT,seed,frame,1]))
        actual_board=search(net,[Request(position,[Plan(33)],[Plan(32)],rng,True)])[0][1]
        summary.append(dict(seed=seed,frame=frame,fresh=ref['fresh'],fish=env.board,
                            previous_terminal_difference=ref['mean'],searched_return=actual_board.action==32))
        tasks.append((position,[Plan(33),Plan(32)]))
        if ref['fresh']:
            _,a,z,_=net.observe([before_entry])
            normal=[Plan(int(a[0,k])) for k in option_indices(a[0],z[0],None,CFG.screen_width,False)]
            extra=[Plan(28+f,True) for f in (0,1) if not before_entry.env.trimmed[f] and 28+f in a[0]]
            slot=int(before_entry.env.frame*CFG.slots/END_FRAME)
            rng=np.random.default_rng(np.random.SeedSequence([SALT,seed,slot,0]))
            base,aug,*_=search(net,[Request(before_entry,normal,extra,rng,False)])[0]
            proposal=Plan(28+env.board,True)
            assert proposal in extra
            summary[-1].update(upstream_legacy=base.action,upstream_joint=aug.action,
                               upstream_planned_return=aug.leave)
            tasks.append((before_entry,[base,proposal]))
        else:
            tasks.append(None)
    for horizon in (8,32,800):
        scores=[[] for _ in tasks]
        # Identical futures across all three cutoff estimates. No game-seed RNG is inherited.
        rng=np.random.default_rng(62269131)
        for _ in range(8):
            futures=rng.integers(1,2**62,size=(len(tasks),16))
            active=[(i,(p[0],p[1],futures[i])) for i,p in enumerate(tasks) if p is not None]
            for (i,_),table in zip(active,sample(net,[p for _,p in active],horizon)):
                scores[i].extend(table[1]-table[0])
        for i,values in enumerate(scores):
            if values:
                name=('upstream' if i%2 else 'board')+'_'+str(horizon)
                summary[i//2][name]=dict(mean=float(np.mean(values)),ci=interval(values),draws=len(values))
        publish(DEST/'cutoffs.json',dict(rows=summary,completed_horizon=horizon))


def main(args):
    import json
    spec = json.loads(json.dumps(protocol()))
    freeze(DEST/'protocol.json', spec)
    if args.action=='check':
        check(Parent(PARENT))
        return
    if args.action=='diagnose':
        diagnose(Parent(PARENT))
        return
    if args.action=='replay':
        old=OUT/'offline-policy-v2/racing-pilot'
        spec=read(old/'protocol.json')
        assert spec['sha256']==HASH and spec['preset']==asdict(CFG)
        block=spec['blocks'][0]
        reference=read(old/'part-0.json')['rows'][:4]
        rows,_=run(Parent(PARENT),[r['seed'] for r in reference],('legacy',),block)
        pairs=[dict(seed=r['seed'],replay=r['score'],archived=b['score'],
                    queries=r['ordinary_queries'],archived_queries=b['queries'])
               for r,b in zip(rows['legacy'],reference)]
        assert all(r['replay']==r['archived'] and r['queries']==r['archived_queries'] for r in pairs),pairs
        publish(DEST/'archived-replay.json',dict(rows=pairs))
        return
    start, total = SEEDS[args.phase]
    if args.action=='examples':
        report=read(DEST/args.phase/'result.json')
        comparison=report['paired']['joint_vs_legacy']
        upstream=report['paired']['joint_vs_board']
        seeds=sorted({comparison['best']['seed'],comparison['worst']['seed'],upstream['worst']['seed']})
        events=[]
        rows,_=run(Parent(PARENT),seeds,trace=events)
        for arm in ARMS:
            expected=[r for r in report['rows'][arm] if r['seed'] in seeds]
            assert rows[arm]==expected,(arm,rows[arm],expected)
        publish(DEST/args.phase/'examples.json',dict(seeds=seeds,events=events,rows=rows))
        return
    if args.action=='direct':
        net=Parent(PARENT)
        live=[]
        for seed in range(start,start+total):
            e=PlanningEnv(trim_decisions=True,first_cut_input_lock=True)
            e.reset(seed)
            live.append((seed,Position(e,ObservationHistory(True))))
        rows=[]
        while live:
            _,ids,logits,_=net.observe([p for _,p in live])
            nxt=[]
            for (seed,p),action in zip(live,ids[np.arange(len(live)),logits.argmax(1)]):
                apply_plan(p,Plan(int(action)))
                if p.env.frame<END_FRAME:
                    nxt.append((seed,p))
                else:
                    rows.append(dict(seed=seed,score=p.env.points,wrong=p.env.wrong))
            live=nxt
        publish(DEST/args.phase/'direct.json',dict(rows=sorted(rows,key=lambda r:r['seed'])))
        return
    if args.action == 'run':
        if args.offset < 0 or not 0 < args.count <= total-args.offset:
            raise ValueError('Block outside frozen seed range')
        file = DEST/args.phase/f'block-{args.offset}-{args.count}.json'
        if file.exists():
            return
        net = Parent(PARENT)
        begin = time.perf_counter()
        rows, work = run(net, range(start+args.offset, start+args.offset+args.count))
        publish(file, dict(rows=rows, seconds=time.perf_counter()-begin, **work))
        print(args.phase,args.offset,args.count,'completed',round(time.perf_counter()-begin,1),flush=True)
    else:
        rows = {arm: [] for arm in ARMS}
        work = Counter()
        block_seconds = []
        for file in sorted((DEST/args.phase).glob('block-*.json')):
            data = read(file)
            for arm in ARMS:
                rows[arm].extend(data['rows'][arm])
            work.update({k:v for k,v in data.items() if k!='rows'})
            block_seconds.append(data['seconds'])
        for records in rows.values():
            records.sort(key=lambda x:x['seed'])
            if [r['seed'] for r in records] != list(range(start,start+total)):
                raise ValueError('Incomplete or overlapping blocks')
        sums = {arm: dict(sum((Counter({k:v for k,v in row.items() if k not in ('seed','score')})
                               for row in records), Counter())) for arm,records in rows.items()}
        pairs = {f'{x}_vs_{y}':pair(rows[x],rows[y]) for x,y in
                 [('joint','legacy'),('board','legacy'),('joint','board')]}
        for x,y in [('joint','legacy'),('board','legacy'),('joint','board')]:
            differences=[dict(seed=r['seed'],delta=r['score']-b['score'],scores=[r['score'],b['score']])
                         for r,b in zip(rows[x],rows[y])]
            pairs[f'{x}_vs_{y}'].update(best=max(differences,key=lambda r:r['delta']),
                                         worst=min(differences,key=lambda r:r['delta']))
        for arm,records in rows.items():
            sums[arm]['games_with_new_return']=sum(r.get('fresh_returns',0)+r.get('revisit_returns',0)>0
                                                    for r in records)
            sums[arm]['games_with_planned_entry']=sum(r['planned_entries']>0 for r in records)
            sums[arm]['branches_per_game']=sums[arm]['branches']/len(records)
        work.update(blocks=len(block_seconds),longest_block_s=max(block_seconds))
        report = dict(stats={k:stats(v) for k,v in rows.items()}, paired=pairs, totals=sums,
                      work=dict(work),rows=rows)
        direct_file=DEST/args.phase/'direct.json'
        if direct_file.exists():
            direct=read(direct_file)['rows']
            assert [r['seed'] for r in direct]==list(range(start,start+total))
            report['direct_control']=dict(stats=stats(direct),legacy_search_vs_direct=pair(rows['legacy'],direct))
        publish(DEST/args.phase/'result.json',report)
        print(pairs,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('run','summarize','check','diagnose','replay','direct','examples'))
    cli.add_argument('phase',choices=SEEDS)
    cli.add_argument('--offset',type=int,default=0)
    cli.add_argument('--count',type=int,default=4)
    main(cli.parse_args())
