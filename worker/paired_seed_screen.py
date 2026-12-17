"""Prioritize seeds for native high-score trials. Projections are never reported as player scores."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import token_rollout
from fresh_trim_train import saved, digest
from search_core import publish
from train_tokens import make_agent
from order_rng import CUTS, FISH_BY_ROLL, OrderStream


OUT = Path(__file__).resolve().parents[1]/'results/expanded-strategy/paired'
CK = OUT/'candidate.pt'


def stream_block(seeds):
    return OrderStream(seeds)


def rank(first,blocks,take):
    # Prefer a quick opening and a low seaweed workload later. Ignore later
    # order within each broad time window since it depends on actual play.
    n = 1 << 20
    ids = torch.arange(n,device='cuda')
    groups = []
    for b in range(blocks):
        seed = first + n*b + ids
        stream = stream_block(seed)
        counts = [torch.zeros(n,dtype=torch.int32,device='cuda') for _ in range(3)]
        early = 0.
        for i in range(25):
            x = stream.draw()%len(FISH_BY_ROLL)
            counts[0] += x < CUTS[0]
            counts[1] += (x>=CUTS[0]) & (x<CUTS[1])
            counts[2] += (x>=CUTS[1]) & (x<CUTS[3])
            if i==11:
                early = .28*(counts[0]+counts[1])+.12*counts[2]
        a,both,wrap = counts
        quality = a.clamp_max(8)+both.clamp_max(8)+.30*wrap + early
        shortlist = quality.topk(8192).indices
        s = seed[shortlist]
        stream.state = [y[shortlist] for y in stream.state]
        rank = quality[shortlist]*.75
        for i in range(25,177):
            x = stream.draw()%len(FISH_BY_ROLL)
            rank += .14*(x<CUTS[1]) - .58*((x>=CUTS[1]) & (x<CUTS[3]))
        groups.append(torch.stack([s, (rank*1000).round().long()],dim=1))
    rows = torch.cat(groups)
    return rows[rows[:,1].topk(take).indices,0].cpu().tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--first',type=int,required=True)
    p.add_argument('--blocks',type=int,default=32)
    p.add_argument('--take',type=int,default=4096)
    args = p.parse_args()
    assert args.take%256==0 and 0<=args.first and args.first+(args.blocks<<20)<=2**31
    key = digest(CK)
    assert key == json.loads((OUT/'result.json').read_text())['sha256']
    torch.set_num_threads(1)
    pool = token_rollout.Pool(256,6,trim_decisions=True,preserve_parent=True)
    try:
        start = time.monotonic()
        probe = stream_block(torch.tensor([args.first,87017803],device='cuda'))
        scalar = [OrderStream(i) for i in [args.first,87017803]]
        for _ in range(180):
            assert probe.draw().tolist()==[s.draw() for s in scalar]
        seeds = rank(args.first,args.blocks,args.take)
        print('Ranked',args.blocks<<20,'seeds in',round(time.monotonic()-start,2),'s',flush=True)
        choose = make_agent(saved(CK),'cuda','greedy',None,torch)
        rows = []
        for offset in range(0,len(seeds),pool.n):
            block = seeds[offset:offset+pool.n]
            results = pool.run(block,False,choose)[0]
            rows.extend(dict(seed=s,projection=int(r[0]),served=int(r[2])) for s,r in zip(block,results))
            rows.sort(key=lambda r:(-r['projection'],-r['served'],r['seed']))
            publish(OUT/f'screen-{args.first}.json',dict(sha256=key,first=args.first,domain=args.blocks<<20,
                    evaluated=len(rows),seconds=time.monotonic()-start,candidates=rows))
            print(len(rows),rows[:3],sum(r['projection']>=8370 for r in rows),flush=True)
    finally:
        pool.close()


if __name__=='__main__':
    main()
