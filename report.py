"""Print validation metrics for the selected checkpoint from each completed run."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def validation_record(run, checkpoint):
    history = run.get("validation", [])
    if checkpoint == "final":
        score = run.get("final_val") or (history[-1] if history else {})
        if "final_step" in run:
            return score, "final.pt", run["final_step"]
        return score, "last logged val", score.get("step")

    if run.get("best_val") is not None:
        score = run["best_val"]
        return score, "best.pt", run.get("best_step", score.get("step"))
    if history:
        if run["task"] == "wikitext":
            score = min(history, key=lambda record: record["bpb"])
        else:
            score = max(history, key=lambda record: record["mean"])
        return score, "best.pt", score["step"]
    return {}, "unavailable", None


def format_metric(run, score, checkpoint):
    if not score:
        return "validation unavailable"
    if run["task"] == "wikitext":
        return f"BPB {score['bpb']:.4f}"
    if run["task"] == "addition":
        prefix, groups = "n", (2, 4, 8, 16, 32)
        subset = run.get("selection_lengths")
    else:
        prefix, groups = "hop", (1, 2, 4, 8)
        subset = run.get("train_hops")

    metric = "node accuracy" if run["task"] == "pointer_memory" else "mean"
    fields = [f"{metric} {score['mean']:.3f}"]
    if subset and set(subset) != set(groups):
        selection = run.get("best_selection_score") if checkpoint == "best" else None
        if selection is None:
            selection = sum(score[str(group)] for group in subset) / len(subset)
        group_names = ",".join(map(str, subset))
        fields.append(f"trained[{group_names}] {selection:.3f}")
    fields.extend(f"{prefix}{group} {score[str(group)]:.3f}" for group in groups)
    return "  ".join(fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=("best", "final"), default="best",
                        help="final displays the last logged validation for legacy runs")
    args = parser.parse_args()
    print(f"{'name':<24} {'params':>10} {'blocks':>10} {'apps':>5}  {'source':<15} {'step':>7}  validation")
    for path in sorted((ROOT / "runs").glob("*/done.json")):
        run = json.loads(path.read_text())
        score, source, step = validation_record(run, args.checkpoint)
        step_label = str(step) if step is not None else "?"
        metric = format_metric(run, score, args.checkpoint)
        print(f"{run['name']:<24} {run['parameters']:10d} {run['block_parameters']:10d} "
              f"{run['block_applications']:5d}  {source:<15} {step_label:>7}  {metric}")


if __name__ == "__main__":
    main()
