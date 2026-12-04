"""Train an atomic-edge LoopGPT to predict the requested endpoint in one forward pass."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from induction import HOPS, graph_intervention, load_split_with_hash, make_example
from model import LoopGPT
from train_pointer_slots import CONTEXT, FRESH_ALL_HOPS_SEED, NODE_COUNT, STOP, VOCAB as SLOT_VOCAB
from train_pointer_slots import encode_graphs, training_prompts

ROOT = Path(__file__).resolve().parent
HOP_ID = {hops: SLOT_VOCAB + i for i, hops in enumerate(HOPS)}
VOCAB = SLOT_VOCAB + len(HOPS)
PRETRAIN_STEPS = 2000


def add_hop_tokens(prompts, rows):
    # Put the supplied hop before the start. The last prompt position predicts the answer.
    hops = torch.tensor([HOP_ID[row["hops"]] for row in rows], dtype=prompts.dtype)
    return torch.cat((prompts[:, :-1], hops[:, None], prompts[:, -1:]), dim=1)


@torch.inference_mode()
def score(model, rows, device, intervene=False):
    prompts, gold = encode_graphs(rows)
    prompts = add_hop_tokens(prompts, rows)
    was_training = model.training
    model.eval()
    guesses, stops = [], []
    try:
        for batch in prompts.split(64):
            batch = batch.to(device)
            token = model(batch)[:, -1].argmax(-1)
            # Generate only the terminator using the first prediction. No node is fed back as a new graph query.
            end = model(torch.cat((batch, token[:, None]), dim=1))[:, -1].argmax(-1)
            guesses.append((token - NODE_COUNT).cpu())
            stops.append((end == STOP).cpu())
    finally:
        model.train(was_training)
    guess = torch.cat(guesses)
    ended = torch.cat(stops)
    hops = torch.tensor([row["hops"] for row in rows])

    def by_hop(indicator):
        values = {str(h): indicator[hops == h].double().mean().item() for h in HOPS}
        values["mean"] = sum(values.values()) / len(values)
        return values

    correct = guess == gold
    result = {**by_hop(correct & ended), "answer_accuracy": by_hop(correct), "end_accuracy": by_hop(ended)}
    if intervene:
        result["graph_intervention"] = graph_intervention(rows, guess.tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dataset-version", choices=("v3",), default="v3")
    parser.add_argument("--run-root", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if args.steps <= PRETRAIN_STEPS:
        parser.error(f"--steps must exceed {PRETRAIN_STEPS} to include mixed-hop training")
    if min(args.layers, args.loops, args.width, args.heads, args.batch) < 1 or args.eval_every < 0:
        parser.error("model sizes and batch must be positive; eval-every must be nonnegative")

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    if args.device == "cpu":
        torch.set_num_threads(1)
    device = torch.device(args.device)
    run = args.run_root / args.name
    run.mkdir(parents=True, exist_ok=True)
    model = LoopGPT(VOCAB, args.width, args.heads, args.layers, args.loops, CONTEXT)
    init_hash = hashlib.sha256()
    for parameter in model.parameters():
        init_hash.update(parameter.detach().numpy().tobytes())
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    graph_rng = random.Random(args.seed + 77)
    crop_rng = torch.Generator().manual_seed(args.seed + 78)
    hop_rng = random.Random(args.seed + 79)
    validation, digest = load_split_with_hash("validation", args.dataset_version)
    metadata = {
        "args": {**vars(args), "run_root": str(args.run_root)}, "report": model.param_report(),
        "dataset_version": args.dataset_version, "validation_sha256": digest, "train_hops": list(HOPS),
        "edge_encoding": "atomic", "architecture": "LoopGPT", "pretrain_steps": PRETRAIN_STEPS,
        "initial_parameters_sha256": init_hash.hexdigest(),
    }
    history, validation_history = [], []
    inputs_hash = hashlib.sha256()
    best_score = -1.0
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        pretraining = step <= PRETRAIN_STEPS
        visible = (2, 4, 8, 16)[(step - 1) // 500] if pretraining else NODE_COUNT
        rows = [make_example(graph_rng, 1 if pretraining else hop_rng.choice(HOPS), args.dataset_version)
                for _ in range(args.batch)]
        slots, answers = training_prompts(rows, visible, crop_rng)
        prompts = add_hop_tokens(slots, rows)
        labels = answers + NODE_COUNT
        inputs_hash.update(prompts.numpy().tobytes())
        inputs_hash.update(labels.numpy().tobytes())
        prompts, labels = prompts.to(device), labels.to(device)
        logits = model(torch.cat((prompts, labels[:, None]), dim=1))
        loss = (F.cross_entropy(logits[:, -2], labels) +
                F.cross_entropy(logits[:, -1], torch.full_like(labels, STOP))) / 2
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 200 == 0 or step == args.steps:
            row = {"step": step, "loss": loss.item(), "phase": "one_hop" if pretraining else "mixed",
                   "visible_edges": visible, "seconds": time.perf_counter() - start}
            history.append(row)
            print(json.dumps({"run": args.name, **row}), flush=True)
            (args.run_root / "CURRENT").write_text(json.dumps({"name": args.name, "steps": args.steps, **row}) + "\n")
        if step == args.steps or (args.eval_every and step % args.eval_every == 0):
            val = score(model, validation, device)
            val.update(step=step, selection_eligible=not pretraining)
            validation_history.append(val)
            print(json.dumps({"run": args.name, "step": step, "validation": val}), flush=True)
            if not pretraining and val["mean"] > best_score:
                best_score = val["mean"]
                best_val = val
                torch.save({**metadata, "step": step, "model": model.state_dict(), "validation": val}, run / "best.pt")

    train_seconds = time.perf_counter() - start
    final_val = validation_history[-1]
    torch.save({**metadata, "step": args.steps, "model": model.state_dict(), "validation": final_val}, run / "final.pt")
    best = torch.load(run / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best["model"])
    best_val_checked = score(model, validation, device, intervene=True)
    best_intervention = best_val_checked.pop("graph_intervention")
    fresh_rng = random.Random(FRESH_ALL_HOPS_SEED)
    fresh = [make_example(fresh_rng, h, args.dataset_version) for h in HOPS for _ in range(256)]
    fresh_score = score(model, fresh, device, intervene=True)
    if model.loops == 1:
        forced = {"validation": {**best_val_checked, "graph_intervention": best_intervention}, "fresh_all_hops": fresh_score}
    else:
        trained_loops = model.loops
        try:
            model.loops = 1
            forced = {"validation": score(model, validation, device, intervene=True),
                      "fresh_all_hops": score(model, fresh, device, intervene=True)}
        finally:
            model.loops = trained_loops

    summary = {
        "task": "pointer_direct", "name": args.name, "seed": args.seed, "steps": args.steps, "batch": args.batch,
        **model.param_report(), "train_hops": list(HOPS), "dataset_version": args.dataset_version,
        "validation_sha256": digest, "edge_encoding": "atomic", "pretrain_steps": PRETRAIN_STEPS,
        "initial_parameters_sha256": init_hash.hexdigest(), "training_inputs_sha256": inputs_hash.hexdigest(),
        "best_val_mean": best_val["mean"], "best_selection_score": best_score, "best_step": best["step"],
        "best_val": best_val, "final_step": args.steps, "final_val": final_val, "train_seconds": train_seconds,
    }
    result = {
        **summary, "history": history, "validation": validation_history, "args": metadata["args"],
        "graph_intervention": best_intervention, "forced_internal_loops_1": forced,
        "fresh_all_hops": {"seed": FRESH_ALL_HOPS_SEED, "count": len(fresh), "count_per_hop": 256, **fresh_score},
    }
    (run / "done.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.run_root / "results.jsonl").open("a") as handle:
        handle.write(json.dumps(summary) + "\n")
    print(json.dumps({"done": args.name, "best_step": best["step"], "fresh_all_hops": fresh_score["mean"]}), flush=True)


if __name__ == "__main__":
    main()
