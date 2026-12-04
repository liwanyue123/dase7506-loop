"""Describe numeric predictions and compare against the known population expectation for each length."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

LENGTHS = (2, 16, 24, 32)
VARIANTS = ("dense1", "shared2", "dense2", "shared4", "dense4")


def error_stats(values):
    return {"mae": mean(values), "median_absolute_error": median(values)} if values else {
        "mae": None, "median_absolute_error": None}


def group_stats(rows, n):
    # These lengths are all even, so E[sum] = n * 999 / 2 is an integer.
    reference = n * 999 // 2
    valid_pairs = [(int(r["raw"]), int(r["gold"])) for r in rows if r["format_valid"]]
    counts = Counter(predicted for predicted, _ in valid_pairs)
    mode_freq = max(counts.values(), default=0)
    modes = [y for y, freq in counts.items() if freq == mode_freq]
    model = error_stats([abs(y-t) for y, t in valid_pairs])
    base = error_stats([abs(reference-t) for _, t in valid_pairs])
    gains = {metric: base[metric] - model[metric] if valid_pairs else None for metric in base}
    units_correct = sum(y % 10 == t % 10 for y, t in valid_pairs)
    return dict(total=len(rows), format_valid=len(valid_pairs), coverage=len(valid_pairs)/len(rows),
                distinct_valid_outputs=len(counts), mode_value=min(modes) if modes else None,
                mode_count=mode_freq, number_of_modes=len(modes), units_correct=units_correct,
                units_accuracy_valid=units_correct/len(valid_pairs) if valid_pairs else None,
                units_accuracy_all=units_correct/len(rows), model_valid=model,
                constant_reference=reference, constant_all=error_stats([abs(reference-int(r["gold"])) for r in rows]),
                constant_valid=base, constant_minus_model_valid=gains)


def read_predictions(path, reference_items):
    groups = {n: {} for n in LENGTHS}
    with path.open() as file:
        for line in file:
            row = json.loads(line)
            n = row["n"]
            if n not in groups:
                continue
            i, raw = row["index"], row["raw"]
            if i in groups[n]:
                raise ValueError(f"{path}: repeated n={n} index={i}")
            expression = row["expression"]
            if not expression.endswith("="):
                raise ValueError(f"{path}: missing equals at n={n} index={i}")
            values = expression[:-1].split("+")
            if len(values) != n or str(sum(map(int,values))) != row["gold"]:
                raise ValueError(f"{path}: invalid reference n={n} index={i}")
            ident = (n, i)
            expected = (expression, row["gold"])
            if reference_items.setdefault(ident, expected) != expected:
                raise ValueError(f"{path}: different evaluation question n={n} index={i}")
            valid = row["ended"] and bool(re.fullmatch(r"0|[1-9][0-9]*", raw))
            if valid != row["format_valid"]:
                raise ValueError(f"{path}: numeric format mismatch n={n} index={i}")
            groups[n][i] = row
    for n, rows in groups.items():
        if set(rows) != set(range(256)):
            raise ValueError(f"{path}: expected 256 fixed indexed test items at n={n}")
    return {str(n): group_stats(list(rows.values()), n) for n, rows in groups.items()}


def summarize(root):
    reference_items, by_seed, missing = {}, {}, []
    for seed in ("seed1", "seed2"):
        result = by_seed[seed] = {}
        for init in ("pretrained", "random"):
            for variant in VARIANTS:
                arm = f"{init}_{variant}"
                arm_dir = root / seed / arm
                native = arm_dir / "final_rows.jsonl"
                if native.is_file():
                    details = {"final": read_predictions(native, reference_items)}
                    result[arm] = details
                else:
                    missing.append(str(native.relative_to(root)))
                    continue
                if variant == "shared2":
                    # L2 at test time is the final arm already reported.
                    details["inference_loops_2"] = {"same_as": "final"}
                    for loops in (1, 4):
                        path = arm_dir / f"inference_loops_{loops}_rows.jsonl"
                        if path.is_file():
                            details[f"inference_loops_{loops}"] = read_predictions(path, reference_items)
                        else:
                            missing.append(str(path.relative_to(root)))
    return dict(complete=not missing, missing=missing,
                definitions={
                    "population_constant": "Each operand is uniform on 0..999. Length n predicts fixed n*499.5.",
                    "mode": "Among format-valid answers; lowest numeric mode shown on ties. mode_count is its frequency.",
                    "units_accuracy_valid": "Correct units digit / format-valid outputs; null when none are valid.",
                    "units_accuracy_all": "Correct units digit / all evaluated items; invalid outputs count as failures.",
                    "errors": "MAE is mean absolute error. The population baseline is scored both on all items and on the model-valid subset.",
                    "constant_minus_model_valid": "Positive means model error is smaller than constant error on the identical valid subset.",
                    "seeds": "Metrics are separate per training seed. The evaluation items repeat across both seeds."},
                unique_items_per_length={str(n): sum(i[0]==n for i in reference_items) for n in LENGTHS},
                by_seed=by_seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args()
    result = summarize(args.root)
    if not any(result["by_seed"].values()):
        raise SystemExit("No formal test predictions found under seed1/ or seed2/")
    tmp = args.out.with_suffix(args.out.suffix + ".partial")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)
    print(json.dumps(dict(complete=result["complete"], arms_by_seed={
        seed: len(arms) for seed, arms in result["by_seed"].items()})))


if __name__ == "__main__":
    main()
