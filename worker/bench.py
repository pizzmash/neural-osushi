"""Benchmark independent instances without other game trials running."""
import argparse
from pathlib import Path
import shutil
import subprocess
import threading
import time
from experiment import ROOT, batch, save


def sample_gpu(stop, samples):
    exe = shutil.which("nvidia-smi")
    if not exe:
        return
    while not stop.is_set():
        r = subprocess.run([exe,"--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits"],
                           capture_output=True,text=True)
        if r.returncode == 0:
            try:
                samples.append([int(x.strip()) for x in r.stdout.splitlines()[0].split(",")])
            except (IndexError,ValueError):
                pass
        stop.wait(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("worker",type=Path)
    p.add_argument("--release", action="store_true")
    a = p.parse_args()
    data = []
    for n in (1,2,4):
        samples, stop = [],threading.Event()
        monitor = threading.Thread(target=sample_gpu,args=(stop,samples))
        monitor.start()
        try:
            if a.release:
                from concurrent.futures import ThreadPoolExecutor
                from inventory import selected
                start=time.perf_counter()
                with ThreadPoolExecutor(n) as pool:
                    runs=list(pool.map(lambda i:selected(a.worker,7400+i),range(n)))
                sec=time.perf_counter()-start
            else:
                runs,sec = batch(a.worker,[(7400+i,"fixed",[0.]*6,False,False) for i in range(n)],n)
        finally:
            stop.set()
            monitor.join()
        data.append(dict(workers=n,wall_seconds=sec,episodes_per_second=n/sec,
                         decisions_per_second=sum(r["actions"] for r in runs)/sec,
                         realtime_factor=180*n/sec,mean_cpu_cores=sum(r["cpu_seconds"] for r in runs)/sec,
                         peak_working_set_mib_per_worker=[r["peak_working_set_mib"] for r in runs],
                         gpu_whole_device_util_percent_and_memory_mib=samples,runs=runs))
        print(n, round(180*n/sec,2), flush=True)
        save(ROOT/"results"/("release-benchmark.json" if a.release else "benchmark.json"),data)
