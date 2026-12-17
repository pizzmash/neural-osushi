"""Compare frozen production policy to same-seed simulation and a matched no-prep control."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
from inventory import OUT, ROOT, play_model, selected
from experiment import save

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("worker",type=Path)
    a=p.parse_args()
    model=json.loads((OUT/"production-model.json").read_text())
    control=dict(model,stocks=[0,0,0,0],variant="matched_no_prep")
    with ThreadPoolExecutor(4) as pool:
        sim=list(pool.map(lambda seed:selected(a.worker,seed,trace=True),range(9300,9303)))
        save(OUT/"production-transfer-simulation.json",sim)
        runs=list(pool.map(lambda seed:play_model(a.worker,seed,control),range(9400,9416)))
        save(OUT/"production-matched-control.json",runs)
    print([r["score"] for r in sim],flush=True)
