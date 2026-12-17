"""Verify archived labels and independent evaluation cohorts, then summarize both players."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from search_report import pair, stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/offline-policy-v2"
SOURCE = ROOT / "results/search-v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def randomization(candidate, reference):
    by_seed = {row["seed"]: row["score"] for row in reference}
    delta = np.array([row["score"] - by_seed[row["seed"]] for row in candidate], dtype=np.int64)
    nonzero = delta[delta != 0]
    observed = abs(nonzero.sum())
    rng = np.random.default_rng(80492)
    draws = 20_000
    extreme = 0
    for _ in range(draws // 100):
        signs = rng.integers(0, 2, (100, len(nonzero)), dtype=np.int8) * 2 - 1
        extreme += int((np.abs(signs @ nonzero) >= observed).sum())
    return dict(method="two-sided paired sign randomization of the mean",
                draws=draws, p=(1 + extreme) / (1 + draws))


def native_summary(rows):
    result = stats(rows)
    times = np.concatenate([row["bridge_ms"] for row in rows])
    result.update(
        wrong=sum(row["incorrect"] for row in rows),
        long_wait_rate=float(np.mean([row["long_waits"] > 0 for row in rows])),
        trap_rate=float(np.mean([row["trap_s"] >= 2 for row in rows])),
        bridge_ms_p50=float(np.median(times)),
        bridge_ms_p95=float(np.quantile(times, .95)),
        seconds_per_game=float(np.mean([row["seconds"] for row in rows])),
        served=float(np.mean([row["served"] for row in rows])),
        distribution=dict(sorted(Counter(str(row["score"]) for row in rows).items())),
    )
    return result


def verify_sources():
    source_seeds = set()
    archive = dict(shards=0, roots=0, trajectory_choices=0)
    for group in ("pilot", "round1", "round2", "trajectory3", "trajectory4"):
        markers = sorted((SOURCE / group).glob("shard-*.json"))
        verify(markers, f"No archived labels in {group}")
        recovered = 0
        for marker in markers:
            meta = read(marker)
            source = marker.with_suffix(".npz")
            verify(sha(source) == meta["sha256"], f"Changed archived labels: {source}")
            with np.load(source) as data, np.load(OUT / "features" / group / source.name) as features:
                verify(str(features["source"]) == meta["sha256"] and len(features["x"]) == meta["roots"],
                       f"Candidate features and game states differ: {source}")
                source_seeds.update(map(int, data["seeds"]))
                executed = features["executed"]
                taken = np.flatnonzero(executed >= 0)
                verify(np.all(data["ids"][taken, executed[taken]] >= 0), f"Illegal logged action: {source}")
                archive["trajectory_choices"] += len(taken)
            archive["shards"] += 1
            recovered += meta["roots"]
        verify(recovered == read(OUT / "features" / group / "coverage.json")["roots"], group)
        archive["roots"] += recovered

    new_labels = dict(episodes=0, roots=0, branches=0)
    for marker in sorted((OUT / "endgame-labels").glob("shard-*.json")):
        meta = read(marker)
        verify(sha(marker.with_suffix(".npz")) == meta["sha256"], f"Changed endgame labels: {marker}")
        first = meta["first_seed"]
        seeds = set(range(first, first + meta["episodes"]))
        verify(source_seeds.isdisjoint(seeds), "Endgame seed reused")
        source_seeds.update(seeds)
        for field in new_labels:
            new_labels[field] += meta[field]
    audit = read(OUT / "data-audit.json")["stages"]
    verify(archive["roots"] == sum(stage["n"] for stage in audit), "Archive is incomplete")
    return source_seeds, archive, new_labels


def verify_seed_domains(source_seeds, spec):
    domains = {"training": source_seeds}
    action_audit = read(OUT / "action-audit.json")
    calibration = read(OUT / "wait-protocol.json")
    historical = read(OUT / "captured-gain.json")
    for name, (first, count) in {
        **{field: spec[field] for field in ("dev", "selection", "test", "unity")},
        "action audit": (action_audit["first_seed"], action_audit["games"]),
        "wait calibration": (calibration["dev_seed"], calibration["dev_n"]),
        "previous online comparison": (historical["first_seed"], historical["n"]),
    }.items():
        seeds = set(range(first, first + count))
        for other, domain in domains.items():
            verify(seeds.isdisjoint(domain), f"Seed overlap between {name} and {other}")
        domains[name] = seeds


def summarize_player(spec, winner):
    rows = read(OUT / "native.json")
    first, count = spec["unity"]
    model_root = ROOT / "results/token-policy-v1"
    names = [Path(os.path.relpath(ROOT / path, model_root)).as_posix()
             for path in (spec["baseline"], winner["model"])]
    expected = {(seed, name) for seed in range(first, first + count) for name in names}
    keys = {(row["seed"], row["model"]) for row in rows}
    verify(len(rows) == 2 * count and keys == expected, "Missing, duplicate, or extra native episodes")
    verify(all(row["audio"] == "muted" and row["charged"] and row["served"] > 0 for row in rows),
           "Native audio, inference timing, or delivery telemetry changed")
    reference, candidate = ([row for row in rows if row["model"] == name] for name in names)
    return dict(reference=native_summary(reference), candidate=native_summary(candidate),
                paired=pair(candidate, reference), test=randomization(candidate, reference))


def main():
    spec = read(OUT / "protocol.json")
    selection = read(OUT / "selection.json")
    winner = selection["winner"]
    verify(sha(ROOT / spec["baseline"]) == spec["sha256"] == selection["reference"], "Changed reference")
    verify(sha(ROOT / winner["model"]) == winner["sha256"], "Changed finalist")
    source_seeds, archive, new_labels = verify_sources()
    verify_seed_domains(source_seeds, spec)

    before = read(OUT / "final/baseline.json")
    after = read(OUT / "final" / (winner["name"] + ".json"))
    first, count = spec["test"]
    for arm, expected_sha in ((before, spec["sha256"]), (after, winner["sha256"])):
        verify(arm["config"]["sha256"] == expected_sha, "Wrong simulator model")
        verify([r["seed"] for r in arm["rows"]] == list(range(first, first + count)), "Unpaired simulator rows")

    simulation = read(OUT / "simulation-result.json")
    verify(simulation["comparison"] == pair(after["rows"], before["rows"]), "Inconsistent simulator score summary")
    result = dict(simulation=simulation, selection=selection,
                  simulation_test=randomization(after["rows"], before["rows"]),
                  archive=archive, new_labels=new_labels, native=None,
                  audit=read(OUT / "action-audit.json")["categories"])
    if simulation["comparison"]["ci"][0] > 0:
        result["native"] = summarize_player(spec, winner)
    target = OUT / "results.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    print("Verified sources", archive, "new labels", new_labels)
    print("Paired simulator", simulation["comparison"])
    if result["native"]:
        print("Paired native", result["native"]["paired"])


if __name__ == "__main__":
    main()
