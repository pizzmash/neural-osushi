"""Paired comparisons of ready last-rice orders. Reuse the existing policy and simulator."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import multiprocessing as mp
import time
import numpy as np
import torch

from last_rice_audit import OUT, SOURCE, Monitor, read, write, sha, RICE, END_FRAME
from phase1_report import action_list
from phase2_search import MODEL, apply_move
from fresh_trim_self import StudentInference
from search_core import Position, continuation_actions
from token_state import ObservationHistory

DRAWS = 8
SEED = 15290162
NAMES = ('score','bonus','delivered','idle','rice','nori','refill_cuts','placed_s',
         'rice_ready_s','next_serve_s','ended_before_next','reveal_lead_s','decisions_after_open',
         'ready_before_end','free_after_open','cut_after_open','remaining_slices')


class Timing(Monitor):
    tracked = -1
    opened = end_refill = refill_slices = after_open = seen = 0

    def record(self, kind, item):
        super().record(kind, item)
        if self.tracked < 0 or self.end_refill:
            return
        if kind == 'open' and item == self.tracked:
            self.opened = self.frame
        elif kind == 'refill_end' and item == RICE:
            self.end_refill = self.frame
        elif kind == 'cut':
            self.refill_slices += 1
            self.after_open += int(bool(self.opened))


def init(dest=OUT):
    global net, OUT
    OUT = dest
    torch.set_num_threads(1)
    assert sha(MODEL) == read(OUT/'frequency.json')['model']
    net = StudentInference(MODEL)


def prepare(row):
    p = Position(Timing(row['seed']), ObservationHistory(True))
    moves = action_list(row['seed'])
    for a in moves[:row['idx']]:
        p.observe()
        p.env.step(a)
    e = p.env
    assert e.frame == row['frame'] and e.stock[RICE] == 1 and not e.refilling[RICE]
    _, ids, z, _ = [v[0] for v in net.observe([p])]
    assert ids[z.argmax()] == row['action'] == moves[row['idx']]
    # The alternative depends only on the frozen policy's original logits.
    alt = next(int(ids[j]) for j in np.argsort(-z, kind='stable') if ids[j] in row['options'])
    assert len(e.given[alt%4]) == 2 and len(e.given[row['action']%4]) < 2
    return p, dict(row, alt=alt, nori=e.stock[8], tray=e.fillets.count(-1),
                   finished_slots=sum(len(g)==2 for g in e.given),
                   plates=[list(v) if v else [] for v in e.orders], given=[list(v) for v in e.given])


def measure(job):
    num, items = job
    roots = sorted([prepare(r) for r in items], key=lambda x:x[1]['frame'])
    y = np.full((len(roots), DRAWS, 2, len(NAMES)), np.nan)
    work = []
    for i,(pos,row) in enumerate(roots):
        futures = np.random.default_rng([SEED,row['seed'],row['idx']]).integers(1,2**62,size=DRAWS)
        for j, future in enumerate(futures):
            for k, a in enumerate((row['action'],row['alt'])):
                p = pos.fork(future)
                e = p.env
                e.tracked = a%4
                tally = [0]*5
                apply_move(p,a,tally)
                assert e.deliveries == pos.env.deliveries+1 and e.stock[RICE] == 0
                assert k or e.placed[-1] == row['placed']
                work.append((p,tally,i,j,k))
    for start in range(0,len(work),320):
        live = work[start:start+320]
        for _ in range(1201):
            live = [job for job in live if job[0].env.frame < END_FRAME]
            if not live: break
            moves = continuation_actions(net, [job[0] for job in live], 'transformer')
            for (p,tally,_,_,_), a in zip(live,moves.tolist()):
                e = p.env
                if e.opened and not e.end_refill:
                    e.seen += 1
                apply_move(p,a,tally)
        assert not live
    for p,tally,i,j,k in work:
        e = p.env
        old = roots[i][0].env
        assert not e.wrong and e.frame == END_FRAME
        assert k or not e.opened
        start = old.frame
        refill = e.end_refill or END_FRAME
        placed = e.placed[old.deliveries:]
        rice, nori = e.rice-old.rice, e.nori-old.nori
        y[i,j,k] = (e.points, len(e.bonus)-len(old.bonus), len(placed),
                    (tally[1]+tally[3]+rice+nori)/60, rice/60, nori/60, e.refill_slices,
                    (placed[0]-start)/60, (refill-start)/60,
                    ((placed[1] if len(placed)>1 else END_FRAME)-start)/60, len(placed)<2,
                    (refill-e.opened)/60 if e.opened else 0, e.seen, bool(e.end_refill),
                    bool(e.seen), e.after_open, 10-e.fillets.count(-1))
    assert np.isfinite(y).all()
    rows = []
    for (_,row),v in zip(roots,y):
        rows.append(dict(**row, scores=v[:,:,0].astype(int).tolist(),
                         base=dict(zip(NAMES,v[:,0].mean(0).tolist())),
                         complete=dict(zip(NAMES,v[:,1].mean(0).tolist()))))
    write(OUT/'paired'/f'{num:03}.json', rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--late-check',action='store_true')
    args = parser.parse_args()
    dest = OUT/'late-check' if args.late_check else OUT
    source = read(dest/'skips.json')
    np.random.default_rng(SEED).shuffle(source)
    tasks = [(i//80,source[i:i+80]) for i in range(0,len(source),80)]
    start = time.monotonic()
    done = 0
    with ProcessPoolExecutor(6, mp_context=mp.get_context('spawn'), initializer=init, initargs=(dest,)) as pool:
        jobs = [pool.submit(measure,t) for t in tasks]
        for fut in as_completed(jobs):
            done += fut.result()
            print(done, round(time.monotonic()-start,1), flush=True)
    assert done == len(source)
    write(dest/'run.json', dict(seed=SEED, draws=DRAWS, parts=len(tasks), n=done,
          branches=done*2*DRAWS, elapsed=time.monotonic()-start, input_sha=sha(dest/'skips.json')))


if __name__ == '__main__':
    main()
