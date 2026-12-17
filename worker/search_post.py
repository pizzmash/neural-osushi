"""Finish the last policy iteration, then compare a fixed shortlist once on fresh development seeds."""
import argparse
from search_study import ROOT,RUN,BASE,execute,read,save,sha

def finish():
    r=read(RUN/"round4-selection.json")["winner"];p=ROOT/r["model"]
    g=read(RUN/"confirm/guided3.json")
    if g['summary']['mean']>r['mean'] and g['summary']['avg']['wrong']==0:p=RUN/'guided3/best.pt'
    spec=dict(parent=str(p.relative_to(ROOT)),sha256=sha(p),data="trajectory4:32",seed=6850000,
              rationale="Continue the strongest raw Transformer by paired confirmation mean, with newer racing targets.")
    path=RUN/'guided4-protocol.json'
    if path.exists() and read(path)!=spec:raise ValueError('Frozen final training parent changed')
    save('guided4-protocol',spec)
    curve=RUN/'guided4/curve.json'
    if not curve.exists() or not read(curve).get('finished'):
        execute('search_guided.py',['guided4','trajectory4:32','--model',p,'--seed',6850000,'--updates',96,'--lr',.000025,'--guide',.28])
    execute('search_eval.py',['policy','confirm/guided4','--model',RUN/'guided4/best.pt','--seed',7400000,
                              '--count',1024,'--batch',128,'--reference','confirm/base'])
def select():
    names=['base','round2-soft','round3-ranking','guided3','regret3','guided4']
    names.extend('round4-'+s for s in ('mirror','imitation','soft','ranking','pair'))
    execute('search_select.py',names)
def planning():
    from pathlib import Path
    winner=ROOT/read(RUN/'deployment-selection.json')['winner']['model']
    arms=[]
    for name,checkpoint in [('racing-base',BASE),('racing-guided3',RUN/'guided3/best.pt')]:
        record=read(RUN/'confirm'/(name+'.json'))
        if record['summary']['n']!=256 or record['config']['sha256']!=sha(checkpoint):raise ValueError('Planning development is incomplete')
        arms.append((name,checkpoint,record))
    if all(sha(winner)!=r['config']['sha256'] for _,_,r in arms):
        execute('search_eval.py',['racing','confirm/racing-deployed','--model',winner,'--seed',7400000,
                                  '--count',256,'--batch',32,'--reference','confirm/base'])
        arms.append(('racing-deployed',winner,read(RUN/'confirm/racing-deployed.json')))
    leaf_by_arm={}
    for name,actor,leaf in [('racing-guided-basevalue',RUN/'guided3/best.pt',BASE),('racing-base-guidedvalue',BASE,RUN/'guided3/best.pt')]:
        rec=read(RUN/'confirm'/(name+'.json'))
        if rec['summary']['n']!=256 or rec['config']['sha256']!=sha(actor) or rec['config']['leaf_sha256']!=sha(leaf):
            raise ValueError('Incomplete actor/value crossover')
        arms.append((name,actor,rec));leaf_by_arm[name]=str(leaf.relative_to(ROOT))
    eligible=[(name,p,r) for name,p,r in arms if r['summary']['avg']['wrong']==0 and r['summary']['tray_stall_rate']<=.01]
    name,p,d=max(eligible,key=lambda item:item[2]['summary']['mean'])
    save('online-selection',dict(winner=str(p.relative_to(ROOT)),evaluation=name,mean=d['summary']['mean'],sha256=sha(p),
         leaf=leaf_by_arm.get(name),arms={k:{'model':str(m.relative_to(ROOT)),'leaf':leaf_by_arm.get(k),
         'mean':r['summary']['mean'],'paired':r['paired']} for k,m,r in arms}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['learn4','select','planning']);a=p.parse_args()
    {'learn4':finish,'select':select,'planning':planning}[a.stage]()
