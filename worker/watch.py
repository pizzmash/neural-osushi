"""Build or verify the local research player and watch a finished policy play."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from trial import EpisodeStopped
from experiment import ROOT, save


def working_player(*, verify_source=False):
    cache = ROOT / "captures/worker-cache.json"
    inputs = [ROOT/"worker/EngineAgent.cs", ROOT/"worker/PlatePolicy.cs", ROOT/"worker/KitchenLink.cs", ROOT/"worker/MenuPolicy.cs", ROOT/"worker/PrepPolicy.cs", ROOT/"worker/StrategyPolicy.cs", ROOT/"worker/StrategyInputs.cs",
              ROOT/"tools/EngineBuilder/Program.cs", ROOT/"tools/ResearchCopy/Program.cs"]
    digest = hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n",b"\n") for p in inputs)).hexdigest()
    installed = Path(os.environ["ProgramFiles(x86)"]) / "Steam/steamapps/common/Make it! Sushi/Make_it_Sushi_Data/Managed/Assembly-CSharp.dll"
    if hashlib.sha256(installed.read_bytes()).hexdigest().upper() != "46AB26C555B9791EB19E81D12FF74BDE1ADECD34218FD9F4B5A2E7A080879BEB":
        raise ValueError("Unsupported Steam build. Revalidate before running.")
    files = ["research-worker.version", "Make_it_Sushi.exe", "Make_it_Sushi_Data/Managed/Assembly-CSharp.dll",
             "Make_it_Sushi_Data/Managed/SushiResearchAgent.dll"]
    cached = None
    if cache.exists():
        record = json.loads(cache.read_text(encoding="utf-8"))
        folder = Path(record["worker"])
        if (folder.parent == Path(tempfile.gettempdir()) and folder.name.startswith("neural-osushi-worker-")
                and digest == record["source"] and set(record["files"]) == set(files)
                and all((folder/k).is_file() and
                    hashlib.sha256((folder/k).read_bytes()).hexdigest()==v for k,v in record["files"].items())):
            if not verify_source:
                return folder
            cached = folder
    for tool in ("ResearchCopy","EngineBuilder"):
        subprocess.run(["dotnet","build",str(ROOT/"tools"/tool),"-v:q"],check=True)
    copy = str(ROOT/"tools/ResearchCopy/bin/Debug/net7.0/ResearchCopy.dll")
    build = ROOT/"tools/EngineBuilder/bin/Debug/net7.0/EngineBuilder.dll"
    local = Path(tempfile.gettempdir())/"neural-osushi-local-46AB26C5"
    # TEMP cleanup may leave a partial directory. Keep it untouched and
    # create a fresh hash-verified source for this build in that case.
    partial = local.exists() and not all((local / name).is_file() for name in
        ("Make_it_Sushi.exe", "Make_it_Sushi_Data/Managed/Assembly-CSharp.dll"))
    with (tempfile.TemporaryDirectory(prefix="neural-osushi-build-") if partial else nullcontext()) as scratch:
        env = dict(os.environ, TMP=scratch, TEMP=scratch) if scratch else None
        if scratch or not local.exists():
            subprocess.run(["dotnet",copy],check=True,env=env)
        research = subprocess.check_output(["dotnet",copy,"verify"],text=True,env=env).strip()
        if cached is not None:
            return cached
        worker = Path(subprocess.check_output(["dotnet",str(build),research,str(inputs[0])],text=True).strip().splitlines()[-1])
    save(cache,dict(source=digest,worker=str(worker),files={k:hashlib.sha256((worker/k).read_bytes()).hexdigest() for k in files}))
    return worker


if __name__ == "__main__":
    from inventory import selected
    p = argparse.ArgumentParser(description="Watch the learned seven-ingredient policy play the local Steam game.")
    p.add_argument("--seed",type=int,default=9500)
    p.add_argument("--count",type=int,default=1)
    p.add_argument("--mute",action="store_true",help="Mute this viewing session from startup.")
    variant=p.add_mutually_exclusive_group()
    variant.add_argument("--architecture",choices=("transformer","mlp","transformer-hybrid","transformer-raw","mlp-raw","search","search-online","distilled","distilled-racing","trim","full-trim-ppo","preserved-trim","fresh-trim","averaged-mc","guided-student","expanded-ppo","expanded-mc","expanded-paired","expanded-phase4"),help="Watch the validation-selected token policy.")
    variant.add_argument("--stage",type=int,choices=(1,2,3,4),help="Watch the selected independent PPO stage.")
    args = p.parse_args()
    if args.count < 1 or args.seed < -(2**31) or args.seed + args.count > 2**31:
        p.error("Choose signed 32-bit seeds and a positive count.")
    if args.architecture is None and args.stage is None and not (ROOT / "results/production-model.json").is_file():
        args.architecture = "expanded-phase4"
    folder = working_player()
    if args.architecture == 'distilled-racing':
        from racing_player import watch_model
        watch_model(folder, args.seed, args.count, not args.mute)
        raise SystemExit(0)
    if args.architecture == "distilled":
        from offline_player import watch_model
        watch_model(folder, args.seed, args.count, not args.mute)
        raise SystemExit(0)
    if args.architecture:
        from token_native import RUN,Predictor,run_player
        if args.architecture=='trim':
            choice='../trim-v1/calibrated/best.pt'
        elif args.architecture=='fresh-trim':
            selection=json.loads((ROOT/'results/fresh-trim/selection.json').read_text())
            choice='../fresh-trim/best.pt'
            if hashlib.sha256((RUN/choice).read_bytes()).hexdigest()!=selection['winner']['sha256']:
                raise ValueError('The selected fresh policy has changed')
        elif args.architecture=='averaged-mc':
            selection=json.loads((ROOT/'results/averaged-mc/selection.json').read_text())
            choice='../averaged-mc/best.pt'
            if hashlib.sha256((RUN/choice).read_bytes()).hexdigest()!=selection['sha256']:
                raise ValueError('The selected Monte Carlo student has changed')
        elif args.architecture=='guided-student':
            report=json.loads((ROOT/'results/trajectory-guided-student/ordinary/result.json').read_text())
            choice='../trajectory-guided-student/ordinary/best.pt'
            if hashlib.sha256((RUN/choice).read_bytes()).hexdigest()!=report['selected_sha256']:
                raise ValueError('The selected guided student has changed')
        elif args.architecture in ('expanded-ppo','expanded-mc','expanded-paired','expanded-phase4'):
            model_dir, filename, hash_key = {
                'expanded-ppo': ('ppo-final', 'best.pt', 'winner'),
                'expanded-mc': ('mc', 'best.pt', 'sha256'),
                'expanded-paired': ('paired', 'candidate.pt', 'sha256'),
                'expanded-phase4': ('phase4', 'candidate.pt', 'sha256'),
            }[args.architecture]
            report = json.loads((ROOT/'results/expanded-strategy'/model_dir/'result.json').read_text())
            choice = f'../expanded-strategy/{model_dir}/{filename}'
            if hashlib.sha256((RUN/choice).read_bytes()).hexdigest() != report[hash_key]:
                raise ValueError('The selected expanded policy has changed')
        elif args.architecture=='preserved-trim':
            result=json.loads((ROOT/'results/preserved-trim/release.json').read_text())
            choice='../preserved-trim/'+result['model']
            if hashlib.sha256((RUN/choice).read_bytes()).hexdigest()!=result['sha256']:
                raise ValueError('Preserved policy checkpoint has changed')
        elif args.architecture=='full-trim-ppo':
            selection=json.loads((ROOT/'results/full-trim-ppo/release.json').read_text())
            choice='../full-trim-ppo/'+selection['model']
            if hashlib.sha256((RUN/choice).read_bytes()).hexdigest()!=selection['sha256']:
                raise ValueError('The selected PPO checkpoint has changed')
        elif args.architecture in ('search','search-online'):
            selection=json.loads((ROOT/'results/search-v1/selection.json').read_text())
            choice=selection['watch'][args.architecture]
            field='pure' if args.architecture=='search' else 'native_online'
            expected=selection['pure_sha256' if field=='pure' else 'native_sha256']
            if hashlib.sha256((ROOT/selection[field]).read_bytes()).hexdigest()!=expected:
                raise ValueError('The selected search-study checkpoint has changed')
        else:
            choice=json.loads((RUN/"selection.json").read_text())[args.architecture]
        bridge=Predictor()
        try:
            for i in range(args.count):
                result=run_player(folder,args.seed+i,choice,bridge,visible=True,audio=not args.mute)
                save(ROOT/"captures"/f"watch-{args.architecture}-{args.seed+i}.json",dict(result,model=choice))
                print(json.dumps(result,ensure_ascii=False),flush=True)
        except EpisodeStopped as stopped:
            print(stopped)
        finally:
            bridge.close()
        raise SystemExit(0)
    for i in range(args.count):
        try:
            if args.stage is None:
                result=selected(folder,args.seed+i,visible=True,trace=True,audio=not args.mute)
            else:
                from simulator_ppo import model_path
                from strategy_experiment import game
                file=model_path(args.stage)
                if not file.is_file(): p.error("This stage does not have a completed checkpoint")
                result=game(folder,args.seed+i,file,visible=True,audio=not args.mute)
        except EpisodeStopped as stopped:
            print(stopped)
            break
        label="watch" if args.stage is None else f"watch-ppo-{args.stage}"
        save(ROOT/"captures"/f"{label}-{args.seed+i}.json",result)
        print(json.dumps(result,ensure_ascii=False),flush=True)
