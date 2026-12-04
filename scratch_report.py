"""Summarize the R6 addition experiments. Run with --root or import report(root)."""
import argparse
import itertools
import json
import statistics
from collections import Counter
from pathlib import Path

MODES = ("direct", "placeholder", "subtotals")
LOOPS = (1, 6)
LENGTHS = ("2", "4", "8", "16", "24", "32")
TARGETS = ("24", "32")
PHASES = ("final", "best")
SCORES = ("accuracy", "structured_answer_accuracy", "full_trace_accuracy", "answer_only_accuracy", "format_accuracy",
          "all_subtotals_accuracy", "target_prefix_accuracy")
MEASURED = ("seconds", "generated_tokens", "tokens_per_second")


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def measured(row, names):
    return {key: row[key] for key in names if key in row}


def audit_phase(phase):
    if not isinstance(phase, dict):
        return None
    out = measured(phase, ("step", *MEASURED))
    out["by_n"] = {}
    for n in LENGTHS:
        values = phase.get("by_n", {}).get(n)
        if isinstance(values, dict):
            # Keep counters and measured diagnostics, never serialize per-example predictions.
            out["by_n"][n] = {key: value for key, value in values.items()
                              if value is None or isinstance(value, (int, float)) or key == "first_subtotal_error"}
    return out


def has_scores(phase, lengths):
    if not phase or not isinstance(phase.get("step"), int):
        return False
    for n in lengths:
        row = phase["by_n"].get(n, {})
        if not (isinstance(row.get("correct"), int) and isinstance(row.get("total"), int)
                and 0 <= row["correct"] <= row["total"] and row["total"] > 0
                and isinstance(row.get("accuracy"), (float, int))):
            return False
    return True


def read_run(runs, name, job, active, heartbeat):
    run = runs / name
    end, fail = run / "done.json", run / "failed.json"
    row = {"name": name}
    if end.exists() and fail.exists():
        row["status"] = "conflicting_completion_and_failure"
    elif fail.exists():
        row.update(status="failed", failure=read_json(fail))
    elif end.exists():
        result = read_json(end)
        if result is None:
            row["status"] = "incomplete_done_json"
        else:
            row["audit"] = {p: audit_phase((result.get("scratch_audit") or {}).get(p)) for p in PHASES}
            if "confirmation_final" in (result.get("scratch_audit") or {}):
                row["confirmation_final"] = audit_phase(result["scratch_audit"]["confirmation_final"])
            row["status"] = ("complete" if all(has_scores(row["audit"][p], LENGTHS) for p in PHASES)
                             else "completed_incomplete_audit")
            row.update(measured(result, ("steps", "best_step", "final_step", "train_seconds",
                                         "train_tokens_per_second", "train_generated_tokens")))
    elif name == active:
        row["status"] = "running"
        if heartbeat.get("name") == name:
            row["current"] = measured(heartbeat, ("step", "steps", "loss", *MEASURED))
    else:
        row["status"] = "queued" if job is not None else "not_scheduled"
    if job is not None:
        row["planned_steps"] = job.get("steps")
    progress = read_json(run / "scratch_progress.json")
    if progress is not None:
        row["latest_validation"] = progress
    return row


def comparison(groups, left, right):
    def label(key):
        return {"layers": 2, "loops": key[0], "mode": key[1]}

    out = {"left": label(left), "right": label(right)}
    for phase in PHASES:
        a, b = groups[left], groups[right]
        seeds = sorted(s for s in a.keys() & b.keys()
                       if all(has_scores(g[s].get("audit", {}).get(phase), TARGETS) for g in (a, b)))
        vals = {}
        for n in TARGETS if seeds else ():
            scores = {}
            for metric in SCORES:
                entries = [(g[s]["audit"][phase]["by_n"][n].get(metric)) for g in (a, b) for s in seeds]
                if all(isinstance(v, (int, float)) for v in entries):
                    lhs, rhs = statistics.mean(entries[:len(seeds)]), statistics.mean(entries[len(seeds):])
                    scores[metric] = {"left": lhs, "right": rhs, "right_minus_left": rhs - lhs}
            vals[n] = scores
        out[phase] = {"paired_seeds": seeds, "by_n": vals}
    return out


def report(root):
    root = Path(root)
    jobs = {j["name"]: j for j in json.loads((root / "jobs.json").read_text())}
    runs = root / "runs"
    heartbeat = read_json(runs / "CURRENT") or {}
    status_path = runs / "STATUS.txt"
    status_lines = status_path.read_text().splitlines() if status_path.exists() else []
    status = status_lines[0] if status_lines else ""
    active = status[8:] if status.startswith("running ") else (heartbeat.get("name") if not status else None)
    groups, rows = {}, []
    for loops, mode in itertools.product(LOOPS, MODES):
        name = f"r6-add-k2-L{loops}-{mode}-s1"
        row = read_run(runs, name, jobs.get(name), active, heartbeat)
        row.update(layers=2, loops=loops, mode=mode, seed=1)
        rows.append(row)
        groups[loops, mode] = {1: row}
    pairs = [((l, x), (l, y)) for l in LOOPS for x, y in itertools.combinations(MODES, 2)]
    pairs.extend(((1, m), (6, m)) for m in MODES)
    return {
        "active_queue_job": active, "statuses": dict(Counter(r["status"] for r in rows)),
        "metric": "accuracy requires the exact canonical final number and EOS; structured_answer_accuracy additionally requires the requested prefix structure; full_trace_accuracy requires the exact target trace and answer",
        "comparison_units": "fraction correct, unweighted mean over common completed seeds",
        "runs": rows, "paired_comparisons": [comparison(groups, left, right) for left, right in pairs],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd())
    print(json.dumps(report(cli.parse_args().root), indent=2, allow_nan=False))
