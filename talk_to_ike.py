#!/usr/bin/env python3
"""Launch IKE locally from a checkout, using a project virtual environment."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def find_model(path, root=ROOT):
    if path:
        model = Path(path).expanduser().resolve()
        if not model.is_file() or model.suffix.lower() != ".ike":
            raise ValueError(f"Expected a local .ike file at {model}")
        return model
    candidates = [p for folder in (root, root / "models") for p in folder.glob("*.ike")
                  if p.is_file()]
    return candidates[0] if len(candidates) == 1 else None


def environment(desktop):
    env = ROOT / ".venv"
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not python.exists():
        if sys.version_info < (3, 10):
            raise ValueError("Install Python 3.10 or newer.")
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
    if desktop and subprocess.call([python, "-c", "import tkinter"]):
        raise ValueError("Install Tk (Ubuntu: sudo apt install python3-tk) or use --web.")
    probe = "from importlib.metadata import version; import torch, yaml; version('ancestor')"
    if subprocess.call([python, "-c", probe], stderr=subprocess.DEVNULL):
        print("Installing IKE dependencies into .venv. The first run needs internet.", flush=True)
        subprocess.run([python, "-m", "pip", "install", "-e", str(ROOT)], check=True)
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Local .ike export (or put one in models/)")
    parser.add_argument("--int8", action="store_true", help="Use CPU INT8")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--web", action="store_true", help="Open Web Studio on localhost")
    modes.add_argument("--prompt", help="Test one prompt in the terminal and exit")
    args = parser.parse_args()
    model = find_model(args.model)
    desktop = not args.web and args.prompt is None
    if not desktop and model is None:
        parser.error("Specify --model FILE or put exactly one .ike file in models/ or the repo root.")
    if args.prompt is not None and not args.prompt.strip():
        parser.error("Enter a non-empty prompt.")
    python = environment(desktop)
    module = "desktop" if desktop else ("web_ui" if args.web else "father_son")
    command = [python, "-m", "ancestor." + module]
    if model:
        command.extend(["--model", str(model)])
    if args.int8:
        command.append("--int8")
    if args.web:
        command.append("--open-browser")
    if args.prompt is not None:
        command.extend(["--prompt", args.prompt])
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"IKE could not start. {exc}")
    except KeyboardInterrupt:
        sys.exit(130)
