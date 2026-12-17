"""Locate reliable action improvements and measure how often the current model misses them."""
import numpy as np
from offline_preferences import OUT, archived_rows
from search_core import publish

def summarize(d):
    opt=d['opt'];valid=opt>=0;z=d['logits'].argmax(1)
    covered=(opt==z[:,None]).any(1)
    r=np.arange(len(opt));inc=(opt==z[:,None]).argmax(1)
    remain=(10800-d['frame'])/60
    out={}
    for lo,hi in ((0,8),(8,20),(20,50),(50,110),(110,181)):
        mask=covered&(remain>lo)&(remain<=hi)
        deltas=[];changes=[]
        for a,b in ((d['left'],d['right']),(d['right'],d['left'])):
            pick=np.where(valid,a,-np.inf).argmax(1)
            diff=b[r,pick]-b[r,inc]
            deltas.append(diff[mask].mean())
            changes.append((pick[mask]!=inc[mask]).mean())
        out[f'{lo}-{hi}']=dict(roots=int(mask.sum()),cross_gain=float(np.mean(deltas)),different=float(np.mean(changes)))
    publish(OUT/'phase-audit.json',out);print(out,flush=True)

if __name__=='__main__':summarize(archived_rows())
