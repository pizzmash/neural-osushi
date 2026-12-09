"""Measure paired evidence in the archived search, using the current direct policy as reference."""
from pathlib import Path
import json
import numpy as np
from search_core import Inference, digest, publish

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/search-v1"
OUT = ROOT / "results/offline-policy-v2"
BASELINE = SOURCE / "round4-soft/best.pt"
EXPECTED = "c1c0f6719f0176c2c4e52aadb65ee8954670c64b102002322dd223ec8ea8e2ec"
STAGES = ("pilot", "round1", "round2", "trajectory3", "trajectory4")
DEV = 10400000
SELECT = 10600000
TEST = 10800000
NATIVE = 11000000


def archived_rows():
    if digest(BASELINE) != EXPECTED:
        raise ValueError("The reference Transformer changed")
    columns = {}
    diagnostics = []
    net = Inference(BASELINE)
    for source_id, name in enumerate(STAGES):
        stage = []
        screened = trees = 0
        for marker in sorted((SOURCE / name).glob("shard-*.json")):
            info = json.loads(marker.read_text())
            file = marker.with_suffix(".npz")
            if digest(file) != info["sha256"]:
                raise ValueError(f"Changed source shard {file}")
            screened += info.get("screen_branches", 0)
            trees += info.get("tree", {}).get("branches", 0)
            with np.load(file) as data:
                state, ids, opt, returns = (data[k] for k in ("state", "ids", "options", "returns"))
                logits, value = net.arrays(state, ids)
                n, width, draws = returns.shape
                valid = opt >= 0
                rows = np.arange(n)
                choices = logits.argmax(1)
                covered = (opt == choices[:, None]).any(1)
                index = (opt == choices[:, None]).argmax(1)
                # Keep all pairwise comparisons, including pairs that exclude the incumbent.
                safe = np.where(valid[:, :, None], returns, 0.)
                if not np.isfinite(safe).all() or np.isfinite(returns).sum() != info["branches"]:
                    raise ValueError("Incomplete or nonfinite sampled returns")
                first, second = np.array_split(safe, 2, axis=2)
                left = first.mean(2)
                right = second.mean(2)
                q = safe.mean(2)
                diff = safe[:, :, None, :] - safe[:, None, :, :]
                se = diff.std(3, ddof=1) / np.sqrt(draws)
                reference = q[rows, index]
                pos = np.where(valid, q, -np.inf).argmax(1)
                winning = left.copy()
                winning[~valid] = -np.inf
                pick = winning.argmax(1)
                gain = right[rows, pick] - right[rows, index]
                conservative = q-reference[:, None]-1.5*se[rows, :, index]
                strong = ((conservative > 15) & valid).any(1) & covered
                real = data["actual_return"] if "actual_return" in data else np.full(n, np.nan)
                target = np.where(np.isfinite(real), real, q[:, 0])
                for key, a in dict(state=state, ids=ids, logits=logits, opt=np.pad(opt, ((0,0),(0,8-width)),constant_values=-1),
                                   q=np.pad(q, ((0,0),(0,8-width))), se=np.pad(se, ((0,0),(0,8-width),(0,8-width))),
                                   left=np.pad(left, ((0,0),(0,8-width))), right=np.pad(right, ((0,0),(0,8-width))),
                                   target=target.astype(np.float32), seeds=data["seeds"], frame=data["frame"],
                                   stage=np.full(n,source_id,np.int8)).items():
                    columns.setdefault(key, []).append(a)
                stage.append(dict(n=n, branches=info["branches"], covered=int(covered.sum()),
                    switch=int(((pos != index) & covered).sum()), strong=int(strong.sum()),
                    cross_gain=float(gain[covered].sum()), value_sq=float(np.square(value-target).sum())))
        total = {k:sum(r[k] for r in stage) for k in stage[0]}
        total.update(name=name, screen_branches=screened, tree_branches=trees,
                     heldout_future_gain=total["cross_gain"]/total["covered"],value_rmse=np.sqrt(total["value_sq"]/total["n"]))
        diagnostics.append(total)
    data = {k:np.concatenate(v) for k,v in columns.items()}
    publish(OUT/"data-audit.json", dict(baseline=EXPECTED,stages=diagnostics))
    return data
