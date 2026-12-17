"""Run one licensed Unity player instance, with local-only per-run logs."""
import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import re
import subprocess
import shutil
import uuid
import time

RESULT = re.compile(r"^SUSHI result seed=(-?\d+) fish=(\d+) score=(\d+) actions=(\d+)$", re.M)

class MemoryCounters(ctypes.Structure):
    _fields_ = [("cb",wintypes.DWORD),("faults",wintypes.DWORD)] + [
        (k, ctypes.c_size_t) for k in ("peak_ws","ws","peak_paged","paged","peak_nonpaged",
                                      "nonpaged","pagefile","peak_pagefile")]


def process_usage(proc):
    handle = wintypes.HANDLE(int(proc._handle))
    times = [ctypes.c_uint64() for _ in range(4)]
    cpu = 0.
    if ctypes.windll.kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
        cpu = (times[2].value + times[3].value) / 1e7
    mem = MemoryCounters()
    mem.cb = ctypes.sizeof(mem)
    ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(mem), mem.cb)
    return cpu, mem.peak_ws / 2**20


class EpisodeStopped(Exception):
    """A visible game closed normally before recording its result."""


def run(worker, out, seed, fish, visible=False, trace=False, paired=False, extra_env=None, stop_event=None, *, audio=False):
    if not -(2**31) <= seed < 2**31:
        raise ValueError("Expected a signed 32-bit game seed")
    worker = Path(worker).resolve()
    out = Path(out).resolve()
    if not worker.name.startswith("neural-osushi-worker-") or not (worker / "Make_it_Sushi_Data/Managed/SushiResearchAgent.dll").is_file():
        raise ValueError("Expected an instrumented EngineBuilder output directory")
    version = worker / "research-worker.version"
    if not audio and (not version.is_file() or version.read_text() != "startup-mute-v1"):
        raise ValueError("Rebuild the research worker with working_player() for silent training.")
    out.mkdir(parents=True, exist_ok=False)
    log = out / "player.log"
    native_log = worker / ("episode-" + uuid.uuid4().hex + ".log")
    args = [str(worker / "Make_it_Sushi.exe"), "-logFile", str(native_log)]
    args += ["-screen-fullscreen", "0", "-screen-width", "1280", "-screen-height", "720"] if visible else ["-batchmode", "-nographics"]
    inherited = {key:value for key,value in os.environ.items() if not key.startswith("SUSHI_")}
    env = dict(inherited, SUSHI_SEED=str(seed), SUSHI_FISH=str(fish), SUSHI_AUTOCLOSE="1",
               SUSHI_TRACE=str(int(trace)), SUSHI_CLOCK="paired" if paired else "native")
    if extra_env:
        env.update(extra_env)
    env["SUSHI_MUTE"] = "0" if audio else "1"
    start = time.perf_counter()
    with subprocess.Popen(args, cwd=worker, env=env) as proc:
        peak_mb = cpu_seconds = 0.
        try:
            while proc.poll() is None:
                if stop_event is not None and stop_event.is_set():
                    raise EpisodeStopped("Environment closed by caller.")
                cpu, memory = process_usage(proc)
                cpu_seconds = max(cpu_seconds,cpu)
                peak_mb = max(peak_mb,memory)
                if time.perf_counter()-start > (300 if visible else 150):
                    raise TimeoutError("Unity episode timed out")
                try:
                    proc.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    pass
            exit_observed=time.perf_counter()
            status = proc.returncode
            cpu_seconds = max(cpu_seconds,process_usage(proc)[0])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if native_log.is_file():
                shutil.copyfile(native_log, log)
                native_log.unlink()
    elapsed = time.perf_counter() - start
    lines = log.read_text(encoding="utf-8", errors="replace")
    found = RESULT.findall(lines)
    if visible and status == 0 and not found and "Exception:" not in lines:
        raise EpisodeStopped("ゲームは結果確定前に終了しました。次の試行は開始しません。")
    if status or len(found) != 1 or "Exception:" in lines:
        raise RuntimeError(f"Trial failed. See {log}")
    recorded_seed, recorded_fish, score, actions = map(int, found[0])
    if (seed, fish) != (recorded_seed, recorded_fish):
        raise ValueError("Worker configuration mismatch")
    result = dict(seed=seed, fish=fish, score=score, actions=actions, visible=visible,
                  elapsed_seconds=round(elapsed, 3), cpu_seconds=round(cpu_seconds,3), peak_working_set_mib=round(peak_mb,1), paired=paired)
    scene = re.search(r"^SUSHI scene-start (\d+)$", lines, re.M)
    if scene:
        result["scene_start_frame"] = int(scene[1])
    if env.get("SUSHI_PROFILE")=="1":
        ticks={k:float(t) for k,t in re.findall(r"^SUSHI timing (\w+)\|([^\n]+)$",lines,re.M)}
        moments=[start]+[ticks[k] for k in ("managed","title","select","load","play","last_play","result")]+[exit_observed,start+elapsed]
        names=("startup","to_title","title","select","load_countdown","play","result_animation","exit","log_copy")
        durations=[b-a for a,b in zip(moments,moments[1:])]
        if min(durations)<-.0001: raise ValueError(f"Invalid process timing boundaries {moments}")
        result["timings_s"]=dict(zip(names,durations))
    if not audio:
        phases = re.findall(r"^SUSHI muted (\w+)$", lines, re.M)
        if phases != ["startup", "title", "end"]:
            raise RuntimeError(f"Could not verify mute throughout the episode. See {log}")
        result["audio"] = "muted"
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if trace:
        rows = [x.removeprefix("SUSHI trace ") for x in lines.splitlines() if x.startswith("SUSHI trace ")]
        if len(rows) != actions:
            raise ValueError("Incomplete decision trace")
        (out / "trace.csv").write_text("step,time,phase,tray,fillet,stocked,orders,score,action\n" +
                                       "\n".join(rows) + "\n", encoding="utf-8")
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("worker", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--fish", type=int, choices=range(7), default=0)
    parser.add_argument("--visible", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--paired", action="store_true")
    a = parser.parse_args()
    print(json.dumps(run(a.worker, a.output, a.seed, a.fish, a.visible, a.trace, a.paired)))
