"""Optimize the actual greedy game score after full-network training."""
import argparse
import time
import numpy as np
import torch
from fresh_trim_train import RUN, BATCH, DEV, Pool, saved, checkpoint, digest, write, evaluate


class GreedyFamily:
    def __init__(self,net):
        self.net=net
        self.d=net.actor[-1].in_features+net.prior.shape[1]

    @torch.inference_mode()
    def features(self,s,x,a):
        s,x,a=[torch.as_tensor(v,device='cuda') for v in (s,x,a)]
        h,_=self.net.action_features(s,x,a)
        h=self.net.actor[:-1](h)
        h2=(x@self.net.prior[:-1]).tanh()
        z=self.net.actor[-1](h).squeeze(-1)+h2@self.net.prior[-1]
        return z.masked_fill(a<0,-10000.),torch.cat((h,h2),2)

    def scores(self,pool,deltas,seeds):
        """Evaluate paired seeds for every readout, even as episodes terminate asynchronously."""
        weights=torch.as_tensor(deltas,device='cuda',dtype=torch.float32)
        n,k=len(weights),len(seeds)
        models=np.repeat(np.arange(n),k)
        instances=np.tile(seeds,n)
        results=[]
        for at in range(0,len(instances),pool.n):
            indices=np.arange(at,at+pool.n).clip(max=len(instances)-1)
            variants=models[indices]
            @torch.inference_mode()
            def decide(s,x,a,episode_ids):
                z,h=self.features(s,x,a)
                z=z+(h*weights[variants[episode_ids],None,:]).sum(2)
                return z.argmax(1).cpu().numpy(),None,None
            metrics,_=pool.run(instances[indices],False,decide,indexed=True)
            results.extend(metrics[:min(pool.n,len(instances)-at),0])
        return np.asarray(results).reshape(n,k)

    def commit_weights(self,delta):
        from copy import deepcopy
        net=deepcopy(self.net)
        with torch.no_grad():
            d=torch.as_tensor(delta,device='cuda',dtype=torch.float32)
            k=net.actor[-1].in_features
            net.actor[-1].weight.add_(d[:k])
            net.prior[-1].add_(d[k:])
        return net


def main(pool,source):
    folder=RUN/'greedy-fit'
    folder.mkdir(exist_ok=True)
    if (folder/'curve.json').exists():
        raise FileExistsError(folder/'curve.json')
    path=RUN/source/'best.pt'
    family=GreedyFamily(saved(path))
    with np.load(RUN/'self-samples.npz') as data:
        z,h=family.features(data['state'][:1024],data['x'][:1024].astype('f'),data['ids'][:1024])
    z,h=z.cpu().numpy(),h.cpu().numpy()
    rng=np.random.default_rng(111504)
    first=69200000
    center=np.zeros(family.d,dtype=np.float32)
    test=np.random.default_rng(8031).normal(0,.075,family.d).astype('f')
    checks=family.scores(pool,np.stack((center,test)),np.arange(69400000,69400064))
    for i,delta in enumerate((center,test)):
        normal=evaluate(family.commit_weights(delta),pool,69400000,128)[:64]
        np.testing.assert_array_equal(checks[i],[r['score'] for r in normal])
    reference=evaluate(family.net,pool,DEV,256)
    best=float(np.mean([r['score'] for r in reference]))
    checkpoint(family.net,folder/'best.pt','greedy-fit',0)
    log=dict(source=source,source_sha256=digest(path),dev=[dict(phase='greedy-fit',step=0,mean=best)],
             best=dict(phase='greedy-fit',step=0,mean=best),curve=[],train_seed=first,
             trainable_readout=family.d,indexed_export_matches=128,updated_trunk_in_pretraining=True)
    begin=time.monotonic()
    for it in range(24):
        base=z+h@center
        directions=rng.standard_normal((8,family.d)).astype('f')
        directions/=np.linalg.norm(directions,axis=1)[:,None]
        for j,u in enumerate(directions):
            dz=h@u
            target=.045 if it<12 else .025
            scales=np.geomspace(.004,1.6,25)
            rates=[((base+dz*t).argmax(1)!=base.argmax(1)).mean() for t in scales]
            directions[j]*=scales[np.argmin(np.abs(np.asarray(rates)-target))]
        bumps=np.concatenate((directions,-directions))
        seeds=np.arange(first+it*1000,first+it*1000+48)
        scores=family.scores(pool,center+bumps,seeds)
        effects=scores[:8].mean(1)-scores[8:].mean(1)
        length=np.abs(effects).sum()
        mixed=(effects@directions/max(length,1)).astype('f')
        order=np.argsort(-scores.mean(1))[:2]
        candidates=np.stack((center,center+mixed,center+bumps[order[0]],center+bumps[order[1]]))
        fresh_seeds=np.arange(first+it*1000+100,first+it*1000+228)
        confirm=family.scores(pool,candidates,fresh_seeds)
        delta=confirm-confirm[:1]
        gain=delta.mean(1)-.5*delta.std(1,ddof=1)/np.sqrt(len(fresh_seeds))
        pick=int(gain.argmax()) if gain.max()>1. else 0
        center=candidates[pick].copy()
        log['curve'].append(dict(step=it+1,games=16*len(seeds)+4*len(fresh_seeds),pick=pick,
                                 measured_delta=float(delta[pick].mean()),seconds=time.monotonic()-begin))
        if pick or it==23:
            net=family.commit_weights(center)
            dev=evaluate(net,pool,DEV,256)
            score=float(np.mean([r['score'] for r in dev]))
            rec=dict(phase='greedy-fit',step=it+1,mean=score)
            log['dev'].append(rec)
            if score>best:
                best=score
                log['best']=rec
                checkpoint(net,folder/'best.pt','greedy-fit',it+1)
            print('greedy-fit',it+1,pick,score,best,flush=True)
        if it>=11 and not any(r['pick'] for r in log['curve'][-6:]):
            break
        write(folder/'curve.json',log)
    log.update(complete=True,seconds=time.monotonic()-begin)
    write(folder/'curve.json',log)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--from-arm',required=True)
    args=cli.parse_args()
    pool=Pool(BATCH,6,trim_decisions=True,preserve_parent=True)
    try:
        torch.set_num_threads(1)
        main(pool,args.from_arm)
    finally:
        pool.close()
