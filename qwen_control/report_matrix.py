"""Report completed Qwen training arms, checking that paired observations are comparable."""
import argparse
import hashlib
import json
import math
import statistics
import tempfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path


INITS = ("pretrained", "random")
ARMS = ("dense1", "shared2", "dense2", "shared4", "dense4")
ORIGINAL_TEST_SHA = "63d20097f848d11ab01aa98a1e54d364441b7a9f2ac8b9073b8a9e53d96dd259"
N24_SHA = "08792518c64c7ac2adc074101d4b3b0ce6f2ad84d91cde23e864443ba8ba48d4"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def rows_check(path, metrics, shared_keys, sample_count, lengths):
    require(metrics["split"] == "test" and metrics["split_sha256"] == ORIGINAL_TEST_SHA and
            metrics["n24_sha256"] == N24_SHA and metrics["n24_seed"] == 240173, f"{path}: wrong test split")
    require(metrics["greedy"] and metrics["max_new_tokens"] == 6, f"{path}: decoding mismatch")
    expected = {(n, i) for n in lengths for i in range(sample_count)}
    rows = defaultdict(dict)
    prompts = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        n, i = r["n"], r["index"]
        key = n, i
        require(key in expected and key not in prompts, f"{path}: duplicate or unexpected row {key}")
        expression, gold = r["expression"], r["gold"]
        operands = expression[:-1].split("+")
        require(expression.endswith("=") and len(operands) == n and
                all(len(word) == 3 and word.isascii() and word.isdigit() for word in operands) and
                str(sum(map(int, operands))) == gold, f"{path}: malformed operands/target at {key}")
        require(not r["correct"] or (r["ended"] and r["raw"] == gold), f"{path}: incorrect exact label {key}")
        prompts[key] = (expression, gold)
        rows[n][i] = r
    require(prompts.keys() == expected, f"{path}: missing test items")
    if shared_keys is not None:
        require(prompts == shared_keys, f"{path}: actual paired problem text differs from a completed run")
    by_n = metrics["by_n"]
    require({int(n) for n in by_n} == set(lengths), f"{path}: mismatched summary lengths")
    num_correct = 0
    for n, indexed in rows.items():
        group = list(indexed.values())
        correct = sum(r["correct"] for r in group)
        valid = sum(r["format_valid"] for r in group)
        truncated = sum(not r["ended"] for r in group)
        errors = [r["absolute_error"] for r in group if r["format_valid"]]
        expected_stats = dict(correct=correct, total=len(group), accuracy=correct/len(group),
                              format_valid=valid, wrong_numeric=valid-correct, truncated=truncated,
                              median_absolute_error_valid=statistics.median(errors) if errors else None)
        require(by_n[str(n)] == expected_stats, f"{path}: row counts disagree with summary for n={n}")
        num_correct += correct
    require(num_correct == metrics["correct"] and len(expected) == metrics["total"], f"{path}: total mismatch")
    return dict(rows), prompts


def compare(reference, candidate):
    result = {}
    for n, ref in reference.items():
        cand = candidate[n]
        gained = sum(cand[i]["correct"] and not r["correct"] for i, r in ref.items())
        lost = sum(r["correct"] and not cand[i]["correct"] for i, r in ref.items())
        paired_errors = [cand[i]["absolute_error"] - r["absolute_error"] for i, r in ref.items()
                         if cand[i]["format_valid"] and r["format_valid"]]
        m = gained + lost
        p = min(1., 2 * sum(math.comb(m, j) for j in range(min(gained, lost) + 1)) / (2**m))
        result[str(n)] = dict(total=len(ref), reference_correct=sum(r["correct"] for r in ref.values()),
                              candidate_correct=sum(r["correct"] for r in cand.values()), gained=gained,
                              lost=lost, delta_correct=gained - lost, delta_pp=100*(gained-lost)/len(ref),
                              mcnemar_two_sided_unadjusted=p, both_numeric=len(paired_errors),
                              lower_abs_error=sum(e < 0 for e in paired_errors),
                              higher_abs_error=sum(e > 0 for e in paired_errors),
                              median_paired_delta_abs_error=statistics.median(paired_errors) if paired_errors else None)
    return result


def report(root):
    result = dict(completed=[], incomplete={}, protocol=None, base_initial_sample_sha256_by_init={},
                  arms={}, training_comparisons={}, inference_sweep={}, inference_comparisons={})
    status = root / "matrix_status.json"
    if status.exists():
        result["queue_status"] = json.loads(status.read_text())
    finals = {}
    shared_problems = None
    for init in INITS:
        for variant in ARMS:
            name = f"{init}_{variant}"
            arm = root / name
            path = arm / "summary.json"
            if not path.is_file():
                result["incomplete"][name] = "started_without_summary" if (arm / "config.json").exists() else "no_summary"
                continue
            s = json.loads(path.read_text())
            c = s["config"]
            loops = int(variant[-1])
            require(c["init"] == init and c["loops"] == loops and
                    (loops == 1 or c["mode"] == variant[:-1]), f"{path}: unexpected routing label")
            require(s["applied_depth"] == 24 + 2*(loops - 1), f"{path}: unexpected applied depth")
            if loops == 1 or c["mode"] == "shared":
                require(s["parameters"] == 494032768, f"{path}: wrong parameter count for tied/unmodified model")
            require(s["trainable_parameters"] == s["parameters"], f"{path}: frozen parameter(s)")
            budget = c["steps"] * c["batch"] * c["accum"]
            history = s["train_history"]
            require(budget == s["samples_seen"] and len(history) == c["steps"] and
                    [h["step"] for h in history] == list(range(1, c["steps"]+1)) and
                    s["effective_batch"] == c["batch"]*c["accum"], f"{path}: incomplete training budget")
            for field in ("train_stream_sha256", "base_initial_sample_sha256"):
                require(len(s[field]) == 64 and all(c in "0123456789abcdef" for c in s[field]), f"{path}: invalid {field}")
            common_keys = ("model", "seed", "data_seed", "steps", "batch", "accum", "lr", "weight_decay", "clip",
                           "lengths", "eval_count", "eval_batch", "device", "start_weights")
            protocol = {k: c[k] for k in common_keys}
            protocol["no_autocast_cache"] = c.get("no_autocast_cache", False)
            protocol["gradient_checkpointing"] = c.get("gradient_checkpointing", False)
            protocol.update({k: s[k] for k in ("samples_seen","train_stream_sha256","train_dtype","autocast",
                                                "optimizer","lr_schedule","adam_betas")})
            protocol["answer_tokens_by_update_sha256"] = digest([h["answer_tokens"] for h in history])
            protocol["eos_token_id"] = s["final_test"]["eos_token_id"]
            if result["protocol"] is None:
                result["protocol"] = protocol
            else:
                differences = {k for k in protocol if protocol[k] != result["protocol"][k]}
                require(not differences, f"{path}: protocol differs in {sorted(differences)}")
            base_hashes = result["base_initial_sample_sha256_by_init"]
            require(base_hashes.setdefault(init, s["base_initial_sample_sha256"]) == s["base_initial_sample_sha256"],
                    f"{path}: base initial parameters differ within {init}")
            final = s["final_test"]
            finals[name], shared_problems = rows_check(arm/"final_rows.jsonl", final, shared_problems,
                                                       c["eval_count"], c["lengths"])
            result["completed"].append(name)
            result["arms"][name] = dict(depth=s["applied_depth"], parameters=s["parameters"],
                                        train_seconds=s["train_seconds"], eval_seconds=s["eval_seconds"],
                                        peak_memory_bytes=s["peak_memory_bytes"], by_n=final["by_n"])
            sweep = s.get("inference_sweep", {})
            require(set(map(int, sweep)) == set(c["sweep_loops"]), f"{path}: missing requested inference sweep")
            if sweep:
                variants = {}
                result["inference_sweep"][name] = {}
                for count, metrics in sweep.items():
                    k = int(count)
                    require(metrics["eos_token_id"] == protocol["eos_token_id"], f"{path}: inconsistent EOS")
                    if k == loops:
                        require(metrics == final, f"{path}: native sweep differs from final test")
                        variants[k] = finals[name]
                    else:
                        variants[k], _ = rows_check(arm/f"inference_loops_{k}_rows.jsonl", metrics,
                                                    shared_problems, c["eval_count"], c["lengths"])
                    result["inference_sweep"][name][str(k)] = metrics["by_n"]
                result["inference_comparisons"][name] = {f"L{b}_minus_L{a}": compare(variants[a], variants[b])
                                                          for a,b in combinations(sorted(variants), 2)}
    if shared_problems is not None:
        result["actual_paired_test_items_sha256"] = digest([(n,i,*shared_problems[n,i]) for n,i in sorted(shared_problems)])
    if len(result["base_initial_sample_sha256_by_init"]) == 2:
        require(len(set(result["base_initial_sample_sha256_by_init"].values())) == 2, "identical pretrained/random initialization fingerprints")
    def add(reference, candidate):
        if reference in finals and candidate in finals:
            result["training_comparisons"][candidate+"_minus_"+reference] = compare(finals[reference], finals[candidate])
    for init in INITS:
        for reference, candidate in (("dense1","shared2"),("dense1","shared4"),("shared2","shared4"),
                                     ("dense1","dense2"),("dense1","dense4"),("dense2","shared2"),("dense4","shared4")):
            add(init+"_"+reference, init+"_"+candidate)
    for arm in ARMS:
        add("random_"+arm, "pretrained_"+arm)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"root directory does not exist: {args.root}")
    result = report(args.root)
    text = json.dumps(result, indent=2, allow_nan=False)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=args.out.parent, prefix=args.out.name+".", delete=False) as tmp:
            tmp.write(text)
        Path(tmp.name).replace(args.out)
        print(f"{len(result['completed'])}/10 complete; {args.out}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
