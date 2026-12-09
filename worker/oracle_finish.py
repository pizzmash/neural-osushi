"""Supplement: bounded endgame search with visible tickets vs the true stream."""
import time
from pathlib import Path
import oracle_search as s
from phase1_replay import END_FRAME, HZ, sha, read, write
from offline_eval import freeze

ROOT = s.OUT/'test'
WINDOW, WIDTH, DEPTH = 7*HZ, 48, 9


def secured(e):
    return e.points + sum(v for f,phase,_,kind,v in e._queue
                          if kind=='points' and (f,phase)<=(END_FRAME,0))


def beam(p, visible):
    # Retain references to the currently visible immutable ticket tuples.
    # Position.with_rng shares tuples but owns all mutable lists. Replacements
    # are new objects, even if they happen to have identical contents.
    p = p.fork(98531002) if visible else s.clone(p)
    current = tuple(p.env.orders)
    best = (secured(p.env),-p.env.frame)
    moves = []
    live = [(p,[])]
    nodes = 0
    for _ in range(DEPTH):
        todo = []
        for pos,tape in live:
            e = pos.env
            for a in e.actions():
                # Restrict the supplement to service orders and board choices.
                if 28<=a<=31: continue
                if a<28 and visible and e.orders[a%4] is not current[a%4]: continue
                q = s.clone(pos)
                q.env.step(a)
                nodes += 1
                key = (secured(q.env),-q.env.frame)
                if key > best:
                    best,moves = key,tape+[a]
                # Every fresh service still needs at least 77 assembly ticks
                # and a delayed credit. Pending points are already counted.
                if q.env.frame+117 < END_FRAME:
                    todo.append((key,q,tape+[a]))
        if not todo: break
        todo.sort(key=lambda t:t[0],reverse=True)
        live = [(q,tape) for _,q,tape in todo[:WIDTH]]
    return moves,best[0],nodes


def prefix(r,arm):
    p = s.start(r['seed'])
    moves = []
    for a in r[arm]['actions']:
        if p.env.frame>=END_FRAME-WINDOW: break
        s.commit(p,[a])
        moves.append(a)
    return p,moves


def solve(rows):
    work = []
    for r in rows:
        b,t = prefix(r,'base')
        u,v = prefix(r,'refined')
        for p,prev,visible in [(b,t,True),(b,t,False),(u,v,False)]:
            moves,bound,nodes = beam(p,visible)
            real = s.clone(p)
            s.commit(real,moves)
            assert secured(real.env)==bound
            work.append((real,prev+moves,nodes,bound,p.env.frame))
    ids = [i for i,(p,*_) in enumerate(work) if p.env.frame<END_FRAME]
    suffix = s.rollout([work[i][0] for i in ids],[{} for _ in ids],0) if ids else []
    logs = dict(zip(ids,suffix))
    result = []
    for j,r in enumerate(rows):
        item = dict(seed=r['seed'])
        for u,k in enumerate(('visible','future','best')):
            i = 3*j+u
            p,moves,nodes,bound,frame = work[i]
            g = s.game(p,moves+logs.get(i,[]),{})
            assert g['score']>=bound
            if k=='best':
                g = max([r['refined'],item['future'],item['visible'],g],key=lambda a:a['score']).copy()
            item[k] = dict(g,nodes=nodes,start_frame=frame)
        result.append(item)
    return result


if __name__=='__main__':
    freeze(ROOT/'finish-protocol.json',dict(source=sha(Path(__file__)),window=WINDOW,width=WIDTH,depth=DEPTH,
          visible='current plates only, fixed dummy stream; commit selected actions then return to actor',
          future='same prefix and search, full stream',best='retain best feasible terminal trajectory'))
    s.init()
    t = time.monotonic()
    for path in sorted(ROOT.glob('part-*.json')):
        dest = path.with_name(path.name.replace('part-','finish-'))
        if dest.exists(): continue
        rows = read(path)['rows']
        extra = solve(rows)
        write(dest,dict(source=sha(path),rows=extra))
        print(path.name,round(time.monotonic()-t,1),[round(sum(q[k]['score']-r['base']['score']
              for q,r in zip(extra,rows))/len(rows),1) for k in ('visible','future','best')],flush=True)
