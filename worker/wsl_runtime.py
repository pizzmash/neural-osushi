"""Start the Linux inference and editing tools from a Windows or WSL checkout."""
import os
from pathlib import Path
import subprocess


def wsl_python(*args):
    root = Path(__file__).resolve().parents[1]
    path = root.as_posix()
    command = ["wsl"]
    if path.startswith("//"):
        host, distro, *parts = path[2:].split("/")
        if host.lower() not in ("wsl.localhost", "wsl$"):
            raise ValueError("Use a local Windows drive or open the WSL checkout through its UNC path")
        command.extend(["-d", distro])
        folder = "/" + "/".join(parts)
    else:
        # wsl.exe accepts a full Windows directory as --cd, including spaces.
        folder = str(root)
    command.extend(["--cd", folder, "--exec"])
    python = os.environ.get("SUSHI_TORCH_PYTHON")
    if not python:
        # Test the Linux symlink from inside the distribution.
        local = ".venv/bin/python"
        exists = subprocess.run([*command, "test", "-x", local], check=False)
        python = local if exists.returncode == 0 else "python3"
    return [*command, python, "-u", *args]
