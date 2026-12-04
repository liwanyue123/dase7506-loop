"""Run the prespecified paired training arms, keeping independent checkpoints per arm."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ARMS = [("dense", 1), ("shared", 2), ("dense", 2), ("shared", 4), ("dense", 4)]


def write_status(path, **values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--accum", type=int, required=True)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data-seed", type=int, default=607041)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--no-autocast-cache", action="store_true")
    a = ap.parse_args()
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "matrix.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    script = Path(__file__).resolve().with_name("train_control.py")
    plan = []
    for mode, loops in ARMS:
        for init in ("pretrained", "random"):
            name = f"{init}_{mode}{loops}"
            arm = root / name
            args = [sys.executable, "-u", str(script), "--project", str(a.project.resolve()), "--model",
                    str(a.model.resolve()), "--out", str(arm), "--mode", mode, "--loops", str(loops),
                    "--init", init, "--steps", str(a.steps), "--batch", str(a.batch), "--accum", str(a.accum),
                    "--seed", str(a.seed), "--data-seed", str(a.data_seed), "--lr", str(a.lr),
                    "--initial-eval-count", "16", "--eval-count", "256", "--eval-batch", "32",
                    "--save-weights", "--log-every", "32"]
            if a.gradient_checkpointing:
                args.append("--gradient-checkpointing")
            if a.no_autocast_cache:
                args.append("--no-autocast-cache")
            if mode == "shared" and loops == 2:
                args.extend(["--sweep-loops", "1", "2", "4"])
            plan.append(dict(name=name, command=args))
    protocol = root / "plan.json"
    if protocol.exists():
        if json.loads(protocol.read_text()) != plan:
            raise RuntimeError("Existing plan differs from the supplied matrix")
    else:
        protocol.write_text(json.dumps(plan, indent=2) + "\n")
    completed = []
    status = root / "matrix_status.json"
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false")
    for job in plan:
        name = job["name"]
        arm = root / name
        arm.mkdir(exist_ok=True)
        if (arm / "summary.json").is_file() and (arm / "final_weights.pt").is_file():
            completed.append(name)
            continue
        write_status(status, completed=completed, current=name, total=len(plan), state="running", time=time.time())
        with (arm / "training.log").open("a") as log:
            print(f"starting {name}", flush=True)
            code = subprocess.run(job["command"], stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        if code or not (arm / "summary.json").is_file():
            write_status(status, completed=completed, current=name, total=len(plan), state="error", code=code, time=time.time())
            raise SystemExit(code or 1)
        completed.append(name)
    write_status(status, completed=completed, current=None, total=len(plan), state="complete", time=time.time())
    print("matrix complete", flush=True)


if __name__ == "__main__":
    main()
