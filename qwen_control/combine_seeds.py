"""Combine two complete, item-paired arithmetic reports without pooling repeated test items."""
import argparse
import json
import math
import tempfile
from pathlib import Path


ARMS = {f"{init}_{variant}" for init in ("pretrained", "random")
        for variant in ("dense1", "shared2", "dense2", "shared4", "dense4")}
RNG_FIELDS = {"seed", "data_seed", "train_stream_sha256", "answer_tokens_by_update_sha256"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def by_length(left, right, protocol, paired=False):
    result = {}
    require(set(left) == set(right) == {str(n) for n in protocol["lengths"]}, "different length list")
    for n in sorted(left, key=int):
        a, b = left[n], right[n]
        count = protocol["eval_count"]
        require(a["total"] == b["total"] == count, f"n={n}: changed test denominator")
        if paired:
            for row in (a,b):
                require(row["gained"] - row["lost"] == row["candidate_correct"] - row["reference_correct"]
                        == row["delta_correct"], f"n={n}: paired counts disagree")
                require(math.isclose(row["delta_pp"], 100 * row["delta_correct"] / count), "wrong pp change")
            result[n] = dict(unique_test_items=count, seed1=dict(a), seed2=dict(b),
                             mean_delta_pp=(a["delta_pp"]+b["delta_pp"])/2)
        else:
            for row in (a,b):
                require(0 <= row["correct"] <= row["format_valid"] <= count and
                        math.isclose(row["accuracy"], row["correct"]/count), f"n={n}: invalid source score")
            result[n] = dict(unique_test_items=count, seed1=dict(a), seed2=dict(b),
                             mean_accuracy=(a["accuracy"]+b["accuracy"])/2)
    return result


def combine(root):
    paths = [root/"seed1/comparison.json", root/"seed2/comparison.json"]
    left,right = [json.loads(p.read_text()) for p in paths]
    for i,r in enumerate((left,right), start=1):
        require(set(r["completed"]) == set(r["arms"]) == ARMS and not r["incomplete"], f"seed{i}: incomplete matrix")
        require(r["protocol"]["seed"] == i, f"seed{i}: training seed contradicts path")
    p1,p2 = left["protocol"], right["protocol"]
    shared = {k:v for k,v in p1.items() if k not in RNG_FIELDS}
    other = {k:v for k,v in p2.items() if k not in RNG_FIELDS}
    if shared != other:
        fields = sorted(k for k in set(other) | set(shared) if k not in other or k not in shared or other[k] != shared[k])
        raise ValueError(f"cross-seed protocol mismatch: {fields}")
    test_sha = left["actual_paired_test_items_sha256"]
    require(test_sha == right["actual_paired_test_items_sha256"] and len(test_sha) == 64, "different frozen questions")
    require((p1["data_seed"] == p2["data_seed"]) == (p1["train_stream_sha256"] == p2["train_stream_sha256"]),
            "source sample stream and data_seed disagree")
    base1,base2 = (r["base_initial_sample_sha256_by_init"] for r in (left,right))
    require(base1["pretrained"] == base2["pretrained"] and base1["random"] != base2["random"],
            "model initialization fingerprints contradict distinct training seeds or pretrained source")
    outputs = dict(protocol=shared, actual_paired_test_items_sha256=test_sha,
                   aggregation="Unweighted means over two training seeds on identical fixed test items. Paired counts and p-values are reported within each seed.",
                   sources={}, arms={}, inference_sweep={}, training_comparisons={}, inference_comparisons={})
    for p,r,label in zip(paths,(left,right),("seed1","seed2")):
        src = {k:r["protocol"][k] for k in sorted(RNG_FIELDS)}
        outputs["sources"][label] = dict(report=str(p), base_initial_sample_sha256_by_init=r["base_initial_sample_sha256_by_init"], **src)
    for name in sorted(ARMS):
        a,b = left["arms"][name], right["arms"][name]
        require(a["depth"]==b["depth"] and a["parameters"]==b["parameters"], f"{name}: changed architecture")
        outputs["arms"][name] = dict(depth=a["depth"], parameters=a["parameters"],
                                     by_n=by_length(a["by_n"], b["by_n"], shared))
    for field in ("training_comparisons","inference_sweep","inference_comparisons"):
        a,b = left[field], right[field]
        require(set(a)==set(b), f"{field}: different set of comparisons")
        if field == "training_comparisons":
            for key in a:
                outputs[field][key] = by_length(a[key],b[key],shared,paired=True)
        else:
            require(set(a)=={"random_shared2","pretrained_shared2"}, f"{field}: expected shared-2 checkpoints")
            for arm in a:
                expected = {"1","2","4"} if field=="inference_sweep" else {"L2_minus_L1","L4_minus_L1","L4_minus_L2"}
                require(set(a[arm]) == set(b[arm]) == expected, f"{field}/{arm}: incomplete inference sweep")
                outputs[field][arm] = {key:by_length(a[arm][key],b[arm][key],shared,paired=field=="inference_comparisons")
                                       for key in a[arm]}
    for init in ("pretrained","random"):
        for l in (2,4):
            for ref in ("dense1", f"dense{l}"):
                key=f"{init}_shared{l}_minus_{init}_{ref}"
                require(key in outputs["training_comparisons"], f"missing base or matched-depth comparison {key}")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Campaign directory containing seed1/ and seed2/")
    parser.add_argument("--out", type=Path, help="Output JSON; omit to write to stdout")
    args = parser.parse_args()
    result = combine(args.root)
    text = json.dumps(result, indent=2, allow_nan=False)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=args.out.parent, prefix=args.out.name+".", delete=False) as tmp:
            tmp.write(text)
        Path(tmp.name).replace(args.out)
        print(f"2 complete paired matrices, {len(result['arms'])} arms/seed: {args.out}")
    else:
        print(text,end="")


if __name__ == "__main__":
    main()
