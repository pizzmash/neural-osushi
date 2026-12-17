"""Compare two complete controller traces, including every observation and the reward sequence."""
import argparse
import json
from pathlib import Path
from experiment import save


def inspect(summary):
    meta = json.loads(summary.read_text(encoding="utf-8-sig"))
    frames = json.loads((Path(meta["trace_path"]) / "decisions.json").read_text())
    return meta, frames


def compare(first, second):
    left, a = inspect(first)
    right, b = inspect(second)
    if left["seed"] != right["seed"] or not a or not b:
        raise ValueError("Expected populated traces of the same seed")
    errors = {}
    for index, (x, y) in enumerate(zip(a, b)):
        for key in set(x["state"]) | set(y["state"]):
            if x["state"].get(key) != y["state"].get(key):
                errors.setdefault(key, []).append(index)
        for key in ("action", "guide"):
            if x[key] != y[key]:
                errors.setdefault(key, []).append(index)
    exact = len(a) == len(b) and left["score"] == right["score"] and not errors
    return dict(exact=exact, seed=left["seed"], lengths=[len(a),len(b)],
                state_fields=len(a[0]["state"]), scores=[left["score"],right["score"]],
                mismatches={k:dict(count=len(v),first=v[0]) for k,v in errors.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first",type=Path)
    p.add_argument("second",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--schema",type=Path)
    args = p.parse_args()
    report = compare(args.first,args.second)
    save(args.output, report)
    if args.schema:
        _, frames = inspect(args.first)
        save(args.schema, dict(version=1,fields=list(frames[0]["state"])))
    print(json.dumps(report))
    raise SystemExit(0 if report["exact"] else 1)
