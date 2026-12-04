import json
import time
from pathlib import Path
from collections import deque

root = Path("/home/wayne/dase7506-loop/runs/qwen_base_loop_dec04_v1")
seen = set()
previous = None
start = time.time()
while True:
    states = []
    for seed in (1, 2):
        current = root / f"seed{seed}"
        statusfile = current / "matrix_status.json"
        if not statusfile.exists():
            continue
        st = json.loads(statusfile.read_text())
        for name in st["completed"]:
            key = seed, name
            if key in seen:
                continue
            rows = json.loads((current / name / "summary.json").read_text())
            scores = rows["final_test"]["by_n"]
            print(json.dumps({"seed":seed, "completed":name,"counts":{n:v["correct"] for n,v in scores.items()},"training_seconds":round(rows["train_seconds"]),"evaluation_seconds":round(rows["eval_seconds"]),"peak_GiB":round(rows["peak_memory_bytes"]/2**30,2)}),flush=True)
            seen.add(key)
        current_step = None
        if st["current"]:
            logfile = current / st["current"] / "training.log"
            if logfile.exists():
                for line in reversed(deque(logfile.open(), maxlen=12)):
                    if line.startswith("{"):
                        try:
                            record = json.loads(line)
                        except ValueError:
                            continue
                        if "step" in record:
                            current_step=record["step"]
                            break
        states.append((seed,st["state"],st["current"],current_step))
        if st["state"]=="error":
            if st["current"]:
                log = current / st["current"] / "training.log"
                if log.exists():
                    print("".join(deque(log.open(),maxlen=12)),flush=True)
            raise SystemExit(1)
    if states!=previous:
        print(json.dumps(states),flush=True)
        previous=states
    if len(seen)==20 and (root/"seed2/comparison.json").exists():
        print("complete",flush=True)
        break
    if (root/"campaign.log").is_file():
        tail = "".join(deque((root/"campaign.log").open(),maxlen=8))
        if "Traceback (most recent call last)" in tail or "ValueError:" in tail:
            print(tail,flush=True)
            raise SystemExit(2)
    if time.time()-start > 6000:
        raise SystemExit(3)
    time.sleep(30)
