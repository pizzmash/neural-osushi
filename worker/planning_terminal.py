"""Hold a ready third-item input in the licensed reference and sweep the last frames."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np

from planning_eval import INDEX, OUT, PROBE_EVENTS, data, pack, write


def capture(releases):
    from strategy_experiment import game, selected_network, working_player
    model, player = selected_network(), working_player()
    name = "planning-terminal"
    manifest_path = OUT / (name+".json")
    old = json.loads(manifest_path.read_text())["runs"] if manifest_path.exists() else []
    done = {r["release_frame"] for r in old}
    def sample(release):
        settings = dict(SUSHI_EVENTS="1", SUSHI_PARITY="1", SUSHI_FRAME_PROBE="1", SUSHI_RELEASE_FRAME=str(release))
        row = game(player, 30501, model, settings=settings)
        return dict(row, case_id=str(release), release_frame=release)
    with ThreadPoolExecutor(2) as pool:
        new = list(pool.map(sample, sorted(set(releases)-done)))
    write(name+".json", dict(calibration=[], test=[30501], model=model.name,
                             runs=sorted(old+new, key=lambda r:r["release_frame"])))
    pack(name)
    inspect()


def inspect():
    name = "planning-terminal"
    manifest = json.loads((OUT / (name+".json")).read_text())
    rows = []
    with np.load(OUT / (name+".npz")) as ar:
        for r in manifest["runs"]:
            key = r["case_id"]
            g = data(ar,key)
            probe = [(int(f),PROBE_EVENTS[k],int(value)) for f,_,k,value,_ in ar[key+"_probe"]]
            hold, plate = next((f,v) for f,k,v in probe if k=="hold")
            release = next((f for f,k,_ in probe if k=="release"), None)
            after = [(f,v) for f,k,v in probe if k=="credit_call" and f>hold+120]
            fr = g["frames"]
            last_slot = fr[:,INDEX[f"served_{plate}_2"]]
            seen = np.flatnonzero((last_slot[:-1]<0)&(last_slot[1:]>=0))+2
            placed = next((int(f) for f in seen if f>hold), None)
            end = next(f for f,k,_ in probe if k=="end")
            if release is not None:
                assert release == r["release_frame"] < end
                if release+1 < end:
                    assert placed == release+1
            else:
                assert r["release_frame"] >= end
            end_sequence = next(int(z[1]) for z in ar[key+"_probe"] if PROBE_EVENTS[z[2]]=="end")
            terminal_credits = [int(z[3]) for z in ar[key+"_probe"]
                                if z[0]==end and z[1]<end_sequence and PROBE_EVENTS[z[2]]=="credit_call"]
            assert int(fr[-1,1])+sum(terminal_credits) == r["score"]
            final_slot = int(g["terminal"][INDEX[f"served_{plate}_2"]])
            if r["release_frame"] >= end-1:
                assert (final_slot>=0) == (release is not None)
            rows.append(dict(requested=r["release_frame"], hold=hold, release=release, placed=placed,
                             credits_before_end_callback=terminal_credits,
                             terminal_slot=final_slot, credits=after, end=end,
                             last_input_score=int(fr[-1,1]), final_score=r["score"]))
    write("planning-terminal-boundaries.json",dict(runs=rows))
    print(rows,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("frames",nargs="*",type=int)
    a=p.parse_args()
    if a.frames: capture(a.frames)
    else: inspect()
