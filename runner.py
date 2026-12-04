"""Run jobs.json one at a time. Append jobs while this process is alive."""
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
JOBS = ROOT / "jobs.json"
PYTHON = sys.executable


def load_jobs():
    jobs = json.loads(JOBS.read_text())
    names = [job["name"] for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")
    return jobs


def write_status(text):
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "STATUS.txt").write_text(text)


def finished(name):
    return (RUNS / name / "done.json").exists() or (RUNS / name / "failed.json").exists()


def build_command(job):
    name = job["name"]
    task = job["task"]
    if task == "wikitext":
        script = "train_wt.py"
    elif task == "induction":
        script = "train_ind.py"
    elif task == "addition":
        script = "train_add.py"
    elif task == "pointer_slots":
        script = "train_pointer_slots.py"
    elif task == "pointer_direct":
        script = "train_pointer_direct.py"
    elif task == "pointer_memory":
        script = "train_pointer_memory.py"
    else:
        raise ValueError(f"unknown task {task!r} for {name}")
    command = [PYTHON, "-u", str(ROOT / script), "--name", name]
    if task == "induction":
        command.extend(["--dataset-version", job["dataset_version"]])
        if "train_hops" in job:
            command.extend(["--train-hops", ",".join(map(str, job["train_hops"]))])
    if task == "pointer_memory":
        command.extend(["--state-feedback", job["state_feedback"], "--reader-steps", str(job["reader_steps"]),
                        "--device", "cuda"])
    for key, flag in (
        ("layers", "--layers"),
        ("loops", "--loops"),
        ("steps", "--steps"),
        ("batch", "--batch"),
        ("width", "--width"),
        ("heads", "--heads"),
        ("seed", "--seed"),
        ("lr", "--lr"),
        ("eval_every", "--eval-every"),
        ("scratch_mode", "--scratch-mode"),
    ):
        if key in job:
            command.extend([flag, str(job[key])])
    if job.get("inject"):
        command.append("--inject")
    if job.get("curriculum"):
        command.append("--curriculum")
    if "train_max_n" in job:
        command.extend(["--train-max-n", str(job["train_max_n"])])
    if job.get("random_position_offset"):
        command.append("--random-position-offset")
    if job.get("scale_audit"):
        command.append("--scale-audit")
    if job.get("skip_loop_sweep"):
        command.append("--skip-loop-sweep")
    if job.get("exclude_eval_pairs"):
        command.append("--exclude-eval-pairs")
    if job.get("edge_curriculum"):
        command.append("--edge-curriculum")
    if "edge_encoding" in job:
        command.extend(["--edge-encoding", job["edge_encoding"]])
    for key, flag in (("train_loop_cycle", "--train-loop-cycle"), ("zero_pad_to", "--zero-pad-to")):
        if key in job:
            command.extend([flag, ",".join(map(str, job[key]))])
    return command


def run_job(job):
    name = job["name"]
    command = build_command(job)
    write_status(f"running {name}\ncommand {' '.join(command)}\nstarted {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    print(json.dumps({"start": name, "command": command}), flush=True)
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode != 0:
        (RUNS / name).mkdir(parents=True, exist_ok=True)
        (RUNS / name / "failed.json").write_text(json.dumps({
            "name": name,
            "returncode": completed.returncode,
            "seconds": time.perf_counter() - started,
        }, indent=2) + "\n")
        print(json.dumps({"failed": name, "returncode": completed.returncode}), flush=True)


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another runner is already using this queue")
        run_queue()


def run_queue():
    while True:
        if (RUNS / "STOP").exists():
            write_status("stopped by runs/STOP\n")
            return
        jobs = load_jobs()
        pending = [job for job in jobs if not finished(job["name"])]
        if not pending:
            write_status(f"idle {time.strftime('%Y-%m-%d %H:%M:%S')}\nqueue empty; waiting for new jobs in jobs.json\n")
            time.sleep(20)
            continue
        done = [job["name"] for job in jobs if finished(job["name"])]
        write_status(
            f"pending {len(pending)} finished {len(done)}\n"
            f"next {pending[0]['name']}\n"
            f"finished {', '.join(done[-12:])}\n"
        )
        run_job(pending[0])


if __name__ == "__main__":
    main()
