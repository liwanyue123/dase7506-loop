"""Train one p-hop induction model. Validation accuracy is the selection metric."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from induction import CONTEXT, HOPS, VOCAB, accuracy_by_hop, collate, load_split_with_hash, loss_targets, make_example
from model import LoopGPT

ROOT = Path(__file__).resolve().parent


def loop_grid(trained_loops):
    return sorted({1, 2, 4, 8, trained_loops, min(16, trained_loops * 2)})


def parse_hops(value):
    try:
        hops = tuple(int(token) for token in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated hops from 1,2,4,8") from exc
    if len(set(hops)) != len(hops) or any(h not in HOPS for h in hops):
        raise argparse.ArgumentTypeError("use distinct hops from 1,2,4,8")
    return hops


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--loops", type=int, required=True)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--inject", action="store_true")
    parser.add_argument("--dataset-version", choices=("v2", "v3"), default="v3",
                        help="v2 allows a return to the start; v3 excludes it. The v1 generator is unavailable.")
    parser.add_argument("--train-hops", type=parse_hops, default=HOPS,
                        help="comma-separated training hops (default: 1,2,4,8)")
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1 or args.eval_every < 0:
        parser.error("--steps and --batch must be positive and --eval-every nonnegative")

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    run = ROOT / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)
    model = LoopGPT(VOCAB, args.width, args.heads, args.layers, args.loops, CONTEXT, inject=args.inject).to(device)
    validation, validation_sha256 = load_split_with_hash("validation", args.dataset_version)
    provenance = {"dataset_version": args.dataset_version, "train_hops": list(args.train_hops),
                  "validation_sha256": validation_sha256}
    checkpoint_metadata = {"args": vars(args), "report": model.param_report(), **provenance}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    rng = random.Random(args.seed)
    history = []
    scores = []
    best_score = -1.0
    best_val = None
    started = time.perf_counter()
    (ROOT / "runs" / "CURRENT").write_text(json.dumps({"name": args.name, "step": 0, "steps": args.steps}) + "\n")

    for step in range(args.steps):
        learning_rate = args.lr * min(1.0, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        examples = [make_example(rng, rng.choice(args.train_hops), args.dataset_version)
                    for _ in range(args.batch)]
        inputs, prompt_lens = collate(examples)
        inputs = inputs.to(device)
        prompt_lens = prompt_lens.to(device)
        targets = loss_targets(inputs, prompt_lens).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(inputs[:, :-1]).float()
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 200 == 0 or step + 1 == args.steps:
            row = {"step": step + 1, "loss": loss.item(), "seconds": time.perf_counter() - started}
            history.append(row)
            print(json.dumps({"run": args.name, **row}), flush=True)
            (ROOT / "runs" / "CURRENT").write_text(json.dumps({"name": args.name, **row}) + "\n")
        if step + 1 == args.steps or (args.eval_every and (step + 1) % args.eval_every == 0):
            accuracy = accuracy_by_hop(model, validation)
            accuracy["step"] = step + 1
            accuracy["selection_mean"] = sum(accuracy[str(h)] for h in args.train_hops) / len(args.train_hops)
            scores.append(accuracy)
            print(json.dumps({"run": args.name, "accuracy": accuracy}), flush=True)
            if accuracy["selection_mean"] > best_score:
                best_score = accuracy["selection_mean"]
                best_val = accuracy
                torch.save({**checkpoint_metadata, "model": model.state_dict(), "step": step + 1,
                            "validation": best_val}, run / "best.pt")

    final_val = scores[-1]
    torch.save({**checkpoint_metadata, "model": model.state_dict(), "step": args.steps,
                "validation": final_val}, run / "final.pt")
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True)["model"])
    extrapolate = []
    trained_loops = model.loops
    for loops in loop_grid(trained_loops):
        model.loops = loops
        accuracy = accuracy_by_hop(model, validation, include_intervention=loops == trained_loops)
        if loops == trained_loops:
            intervention = accuracy.pop("graph_intervention")
        accuracy["loops"] = loops
        extrapolate.append(accuracy)
        print(json.dumps({"run": args.name, "extrapolate": accuracy}), flush=True)
    model.loops = trained_loops
    result = {
        "task": "induction",
        "name": args.name,
        "seed": args.seed,
        "train_seconds": time.perf_counter() - started,
        "steps": args.steps,
        "batch": args.batch,
        **model.param_report(),
        **provenance,
        "best_val_mean": best_val["mean"],
        "best_selection_score": best_score,
        "best_step": best_val["step"],
        "best_val": best_val,
        "final_val": final_val,
        "final_step": final_val["step"],
        "extrapolate_checkpoint": "best.pt",
        "graph_intervention": intervention,
        "validation": scores,
        "extrapolate": extrapolate,
        "history": history,
    }
    (run / "done.json").write_text(json.dumps(result, indent=2) + "\n")
    summary = {key: result[key] for key in (
        "task", "name", "seed", "layers", "loops", "block_applications", "parameters", "inject",
        "dataset_version", "train_hops", "validation_sha256", "best_val_mean", "best_selection_score",
        "best_step", "best_val", "final_val", "final_step", "train_seconds"
    )}
    with (ROOT / "runs" / "results.jsonl").open("a") as handle:
        handle.write(json.dumps(summary) + "\n")
    print(json.dumps({"done": args.name, "best_selection_score": best_score}), flush=True)


if __name__ == "__main__":
    main()
