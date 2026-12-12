#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description="Train a configured ViP-MAE dataset workflow")
    parser.add_argument("--config", required=True)
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments forwarded after --")
    options = parser.parse_args()
    config_path = (ROOT / options.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    workflow = (ROOT / config["training"]["workflow"]).resolve()
    if not workflow.is_file() or ROOT not in workflow.parents:
        parser.error("configured workflow must be a file inside this project")
    forwarded = options.args[1:] if options.args[:1] == ["--"] else options.args
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    raise SystemExit(subprocess.call([sys.executable, str(workflow), *forwarded], cwd=ROOT, env=env))

if __name__ == "__main__":
    main()