"""Compare decision traces, including accepted phase transitions and scoring events."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path


def changes(rows, columns):
    events = []
    for row in rows:
        state = tuple(row[c] for c in columns)
        if not events or events[-1][0] != state:
            events.append((state, float(row["time"])))
    return events


def compare(left, right):
    def read(path):
        with Path(path).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    a, b = read(left), read(right)
    if not a or not b:
        raise ValueError("Empty trace")
    counts = Counter()
    first = None
    for i, (x, y) in enumerate(zip(a, b)):
        different = [c for c in x if x[c] != y[c]]
        counts.update(different)
        if different and first is None:
            first = dict(step=i, fields=different, left=x, right=y)
    report = dict(lengths=[len(a), len(b)], first_difference=first, differences=dict(counts))
    for key, cols in {"score_events":["score"], "phase_events":["phase"], "order_events":["orders"]}.items():
        e, f = changes(a, cols), changes(b, cols)
        same = [s for s,t in e] == [s for s,t in f]
        report[key] = dict(counts=[len(e),len(f)], same_sequence=same,
                           max_time_difference=round(max(abs(t-u) for (_,t),(_,u) in zip(e,f)),3) if same else None)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("left")
    p.add_argument("right")
    p.add_argument("--out", type=Path)
    p.add_argument("--exact", action="store_true")
    args = p.parse_args()
    report = compare(args.left, args.right)
    result = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(result + "\n", encoding="utf-8")
    print(result)
    if args.exact and (len(set(report["lengths"])) > 1 or report["differences"]):
        raise SystemExit(1)
