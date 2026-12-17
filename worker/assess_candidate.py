import argparse
import json
from experiment import ROOT,batch,save

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    from pathlib import Path
    p.add_argument("worker",type=Path)
    args=p.parse_args()
    model=json.loads((ROOT/"results/model.json").read_text(encoding="utf-8"))
    jobs=[(8000+i,"learned",model["weights"],False,False) for i in range(16)]
    runs,seconds=batch(args.worker,jobs,4)
    save(ROOT/"results"/"plate-selected-evaluation.json",dict(model=model,seconds=seconds,runs=runs))
    print([r["score"] for r in runs])
