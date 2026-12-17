"""Keep reproducible numeric trajectories independent of private Unity logs."""
import csv
import gzip
import json
from pathlib import Path
from experiment import ROOT, MODEL

def export():
    target = ROOT/"results"/"training-choices.jsonl.gz"
    with gzip.open(target,"wt",encoding="utf-8") as out:
        for epoch in json.loads(MODEL.read_text(encoding="utf-8"))["curve"]:
            for run in epoch["runs"]:
                log = ROOT/run["path"]/"player.log"
                rows = [line[13:] for line in log.read_text(encoding="utf-8",errors="replace").splitlines()
                        if line.startswith("SUSHI choice ")]
                out.write(json.dumps({"seed":run["seed"],"score":run["score"],"choices":rows})+"\n")
    for source,label in [("cadence-600-a","headless"),("cadence-600-visible","visible")]:
        with (ROOT/"captures"/source/"trace.csv").open("rb") as src:
            with gzip.open(ROOT/"results"/f"paired-600-{label}.csv.gz","wb") as dst:
                dst.write(src.read())

if __name__=="__main__":
    export()
