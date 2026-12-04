"""Check the logged results cited in the report. No GPU and no retraining."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"


def load(name):
    return json.loads((RUNS / name / "done.json").read_text())


def counts(block, hop):
    cell = block["counts"][str(hop)]
    return cell["correct"], cell["total"]


def expect(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    soft = [load(f"r3-hop-memory-soft-s{seed}") for seed in (1, 2)]
    hidden = [load(f"r3-hop-memory-hidden-s{seed}") for seed in (1, 2)]
    for run in soft:
        expect(run["parameters"] == 5168, "soft memory parameter count")
        expect(counts(run["best_val"], 8) == (256, 256), "soft validation 8-hop")
        expect(counts(run["best_val"]["forced_first_round"], 8) == (21, 256), "soft one-read validation")
        expect(counts(run["fresh"], 8) == (256, 256), "soft fresh 8-hop")
        expect(counts(run["fresh"]["forced_first_round"], 8) == (22, 256), "soft one-read fresh")
        expect(run["graph_intervention"]["overall"]["both_correct_rate"] == 1.0, "graph swap")
        weights = run["selector_weights"]["8"]
        expect(weights.index(max(weights)) == 7 and max(weights) > 0.99, "hop-8 selector")
    for run in hidden:
        correct, total = counts(run["best_val"], 8)
        one, _ = counts(run["best_val"]["forced_first_round"], 8)
        expect((correct, total, one) == (21, 256, 21), "hidden state stays at one read")

    direct = {1: load("r3-hop-direct-k2-L1"), 4: load("r3-hop-direct-k2-L4")}
    expect(abs(direct[1]["fresh_all_hops"]["8"] - 25 / 256) < 1e-12, "direct one loop")
    expect(abs(direct[4]["fresh_all_hops"]["8"] - 12 / 256) < 1e-12, "direct four loops")
    for loops in (1, 4):
        run = load(f"r3-hop-factor-k2-L{loops}-curr")
        expect(run["fresh_all_hops"]["8"] == 1.0, "factorized outer loop")
        expect(abs(run["fresh_all_hops"]["forced_one_read"]["8"] - 22 / 256) < 1e-12, "factorized one read")
    full = {1: load("r3-hop-factor-k2-L1-full"), 4: load("r3-hop-factor-k2-L4-full")}
    expect(abs(full[1]["fresh_all_hops"]["8"] - 228 / 256) < 1e-12, "factorized one loop, no curriculum")
    expect(abs(full[4]["fresh_all_hops"]["8"] - 16 / 256) < 1e-12, "factorized four loops, no curriculum")

    looped = load("r2-wt-k4-L3")
    untied = load("r2-wt-k12-L1")
    expect((looped["parameters"], untied["parameters"]) == (1088256, 2674432), "WikiText sizes")
    expect(abs(looped["best_val_bpb"] - 1.7277076146442945) < 1e-12, "looped BPB")
    expect(abs(untied["best_val_bpb"] - 1.6804108402225377) < 1e-12, "untied BPB")

    shallow = load("r6-add-k2-L1-direct-s1")
    deep = load("r6-add-k2-L6-direct-s1")
    expect(shallow["best_val"]["32"] == 1 / 256, "addition validation, one loop")
    expect(deep["best_val"]["32"] == 16 / 256, "addition validation, six loops")
    audit = json.loads((ROOT / "results" / "addition_final_greedy_audit.json").read_text())
    by_name = {row["run"]: row for row in audit["table"]}
    expect(by_name["r6-add-k2-L1-direct-s1"]["primary"]["32"]["correct"] == 1, "greedy 32-add")
    expect(by_name["r6-add-k2-L6-direct-s1"]["primary"]["32"]["correct"] == 14, "greedy looped 32-add")
    expect(by_name["r6-add-k2-L6-direct-s1"]["independent_confirmation"]["32"]["correct"] == 17, "fresh 32-add")
    expect(by_name["r6-add-k2-L1-direct-s1"]["primary"]["24"]["correct"] == 0, "24-add")
    expect(by_name["r6-add-k2-L6-direct-s1"]["primary"]["24"]["correct"] == 0, "looped 24-add")

    qwen = json.loads((ROOT / "results" / "two_seed_comparison.json").read_text())
    cell = qwen["training_comparisons"]["pretrained_shared4_minus_pretrained_dense1"]["32"]
    expect(cell["seed1"]["reference_correct"] == 0 and cell["seed1"]["candidate_correct"] == 1, "Qwen seed 1")
    expect(cell["seed2"]["reference_correct"] == 0 and cell["seed2"]["candidate_correct"] == 0, "Qwen seed 2")
    print("reported logs match the paper")


if __name__ == "__main__":
    main()
