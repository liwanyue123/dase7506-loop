"""Learn single-edge retrieval in LoopGPT and compose the learned reader at evaluation."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from induction import CONTEXT as CHAR_CONTEXT, END as CHAR_STOP, HOPS, NODES, STOI, VOCAB as CHAR_VOCAB
from induction import graph_intervention, load_split_with_hash, make_example
from model import LoopGPT

ROOT = Path(__file__).resolve().parent
NODE_COUNT = len(NODES)
NODE_TO_ID = {symbol: i for i, symbol in enumerate(NODES)}
EDGE_OFFSET = 2 * NODE_COUNT
STOP = EDGE_OFFSET + NODE_COUNT ** 2
VOCAB = STOP + 1
CONTEXT = 20
DIAGNOSTIC_SEED = 90173
FRESH_ALL_HOPS_SEED = 482901


class EdgeEmbedding(nn.Embedding):
    """Place the two endpoints of each displayed edge in a single input position."""

    def forward(self, ids):
        pair = (ids - EDGE_OFFSET).clamp(0, NODE_COUNT ** 2 - 1)
        source = super().forward(pair // NODE_COUNT)
        destination = super().forward(NODE_COUNT + pair % NODE_COUNT)
        is_edge = (ids >= EDGE_OFFSET) & (ids < STOP)
        return torch.where(is_edge.unsqueeze(-1), (source + destination) * (2 ** -0.5), super().forward(ids))


class SlotGPT(LoopGPT):
    def __init__(self, width, heads, layers, loops):
        super().__init__(VOCAB, width, heads, layers, loops, CONTEXT)
        embedding = EdgeEmbedding(VOCAB, width)
        embedding.weight = self.token.weight
        self.token = embedding


def build_model(encoding, width, heads, layers, loops):
    if encoding == "factor":
        return SlotGPT(width, heads, layers, loops)
    if encoding == "atomic":
        return LoopGPT(VOCAB, width, heads, layers, loops, CONTEXT)
    return LoopGPT(CHAR_VOCAB, width, heads, layers, loops, CHAR_CONTEXT)


def native_prompt(prompts, encoding):
    if encoding != "char":
        return prompts
    # Reconstruct the v3 format exactly: ab|cd|...|=q1. Each read asks for one hop.
    edges = prompts[:, :-1] - EDGE_OFFSET
    triples = torch.stack((edges // NODE_COUNT, edges % NODE_COUNT, torch.full_like(edges, STOI["|"])), dim=-1)
    query = prompts[:, -1:]
    return torch.cat((triples.flatten(1), torch.full_like(query, STOI["="]), query,
                      torch.full_like(query, STOI["1"])), dim=1)


def encode_graphs(rows):
    prompts, answers = [], []
    for row in rows:
        prompt_length = row["prompt_len"]
        edges, query = row["text"][:prompt_length].split("=")
        slots = [EDGE_OFFSET + NODE_COUNT * NODE_TO_ID[edge[0]] + NODE_TO_ID[edge[1]]
                 for edge in edges[:-1].split("|")]
        prompts.append(slots + [NODE_TO_ID[query[0]]])
        answers.append(NODE_TO_ID[row["text"][prompt_length]])
    return torch.tensor(prompts), torch.tensor(answers)


def training_prompts(rows, visible, crop_rng):
    prompts, answers = encode_graphs(rows)
    if visible < NODE_COUNT:
        edges, query = prompts[:, :-1], prompts[:, -1:]
        # Sample distractors using only displayed edges and the query, retaining their random display order.
        ranks = torch.rand(edges.shape, generator=crop_rng)
        ranks.masked_fill_((edges - EDGE_OFFSET) // NODE_COUNT == query, -1)
        keep = ranks.argsort(dim=1)[:, :visible].sort(dim=1).values
        prompts = torch.cat((edges.gather(1, keep), query), dim=1)
    return prompts, answers


@torch.inference_mode()
def score(model, rows, device, encoding, include_intervention=False):
    """One learned read per requested hop. Invalid predictions remain failures on subsequent hops."""
    was_training = model.training
    model.eval()
    prompts, gold = encode_graphs(rows)
    requested = torch.tensor([row["hops"] for row in rows])
    last_guess = torch.full_like(gold, -1)
    last_stop = torch.zeros_like(gold, dtype=torch.bool)
    first_guess = torch.full_like(gold, -1)
    first_stop = torch.zeros_like(gold, dtype=torch.bool)
    for hops in sorted(set(requested.tolist())):
        for batch in (requested == hops).nonzero().flatten().split(64):
            prompt = prompts[batch].to(device)
            valid = torch.ones(len(batch), dtype=torch.bool, device=device)
            for read in range(1, hops + 1):
                native = native_prompt(prompt, encoding)
                prediction = model(native)[:, -1].argmax(-1)
                node = prediction if encoding == "char" else prediction - NODE_COUNT
                valid &= (node >= 0) & (node < NODE_COUNT)
                if read == 1 or read == hops:
                    # This uses the model's emitted symbol, even when it is incorrect.
                    suffix = model(torch.cat((native, prediction[:, None]), dim=1))[:, -1].argmax(-1)
                    guess = torch.where(valid, node, -1).cpu()
                    ended = (suffix == (CHAR_STOP if encoding == "char" else STOP)).cpu()
                    if read == 1:
                        first_guess[batch], first_stop[batch] = guess, ended
                    if read == hops:
                        last_guess[batch], last_stop[batch] = guess, ended
                if read < hops:
                    # Invalid rows use a placeholder query for batching and can never score as correct.
                    prompt = torch.cat((prompt[:, :-1], node.clamp(0, NODE_COUNT - 1)[:, None]), dim=1)
    model.train(was_training)

    def by_hop(indicator):
        result = {str(h): indicator[requested == h].float().mean().item() for h in HOPS if (requested == h).any()}
        result["mean"] = sum(result.values()) / len(result)
        return result

    def metrics(guess, ended):
        answer = guess == gold
        return {**by_hop(answer & ended), "answer_accuracy": by_hop(answer), "end_accuracy": by_hop(ended)}

    result = metrics(last_guess, last_stop)
    result["selection_mean"] = result["1"]
    result["forced_one_read"] = metrics(first_guess, first_stop)
    if include_intervention:
        result["graph_intervention"] = graph_intervention(rows, last_guess.tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--edge-encoding", choices=("factor", "atomic", "char"), default="factor")
    parser.add_argument("--edge-curriculum", action="store_true",
                        help="show 2/4/8 edges in the first three 500-step stages, then all 16")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dataset-version", choices=("v3",), default="v3")
    parser.add_argument("--run-root", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if min(args.layers, args.loops, args.steps, args.batch, args.width, args.heads) < 1 or args.eval_every < 0:
        parser.error("model sizes, step count, and batch size must be positive; eval-every must be nonnegative")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    run = args.run_root / args.name
    run.mkdir(parents=True, exist_ok=True)
    model = build_model(args.edge_encoding, args.width, args.heads, args.layers, args.loops).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    # Independent streams keep full training graphs/queries identical with or without the curriculum.
    graph_rng = random.Random(args.seed + 77)
    crop_rng = torch.Generator().manual_seed(args.seed + 78)
    validation, digest = load_split_with_hash("validation", args.dataset_version)
    one_hop = [row for row in validation if row["hops"] == 1]
    metadata = {
        "args": {**vars(args), "run_root": str(args.run_root)}, "report": model.param_report(),
        "dataset_version": args.dataset_version, "validation_sha256": digest, "train_hops": [1],
        "edge_curriculum": args.edge_curriculum, "architecture": type(model).__name__, "edge_encoding": args.edge_encoding,
    }
    history, validation_history = [], []
    best_score = -1.0
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        visible = (2, 4, 8, 16)[min(3, (step - 1) // 500)] if args.edge_curriculum else NODE_COUNT
        rows = [make_example(graph_rng, 1, args.dataset_version) for _ in range(args.batch)]
        prompts, labels = training_prompts(rows, visible, crop_rng)
        prompts = native_prompt(prompts.to(device), args.edge_encoding)
        labels = labels.to(device)
        if args.edge_encoding != "char":
            labels = labels + NODE_COUNT
        logits = model(torch.cat((prompts, labels[:, None]), dim=1))
        loss = (F.cross_entropy(logits[:, -2], labels) +
                F.cross_entropy(logits[:, -1], torch.full_like(labels, CHAR_STOP if args.edge_encoding == "char" else STOP))) / 2
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 200 == 0 or step == args.steps:
            record = {"step": step, "loss": loss.item(), "visible_edges": visible, "seconds": time.perf_counter() - start}
            history.append(record)
            print(json.dumps({"run": args.name, **record}), flush=True)
            (args.run_root / "CURRENT").write_text(json.dumps({"name": args.name, "steps": args.steps, **record}) + "\n")
        if step == args.steps or (args.eval_every and step % args.eval_every == 0):
            selection = score(model, one_hop, device, args.edge_encoding)
            selection["step"] = step
            validation_history.append(selection)
            print(json.dumps({"run": args.name, "step": step, "val_one_hop": selection["1"]}), flush=True)
            if selection["1"] > best_score:
                best_score = selection["1"]
                best_step = step
                torch.save({**metadata, "model": model.state_dict(), "step": step, "selection": selection}, run / "best.pt")

    train_seconds = time.perf_counter() - start
    final_val = score(model, validation, device, args.edge_encoding)
    final_val["step"] = args.steps
    torch.save({**metadata, "model": model.state_dict(), "step": args.steps, "validation": final_val}, run / "final.pt")
    best = torch.load(run / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best["model"])
    best_val = score(model, validation, device, args.edge_encoding, include_intervention=True)
    intervention = best_val.pop("graph_intervention")
    best_val["step"] = best_step
    torch.save({**best, "validation": best_val}, run / "best.pt")
    fresh_rng = random.Random(DIAGNOSTIC_SEED)
    fresh = [make_example(fresh_rng, 1, args.dataset_version) for _ in range(1024)]
    fresh_score = score(model, fresh, device, args.edge_encoding, include_intervention=True)
    new_rng = random.Random(FRESH_ALL_HOPS_SEED)
    new_rows = [make_example(new_rng, hops, args.dataset_version) for hops in HOPS for _ in range(256)]
    new_score = score(model, new_rows, device, args.edge_encoding, include_intervention=True)
    summary = {
        "task": "pointer_slots", "name": args.name, "seed": args.seed, "steps": args.steps, "batch": args.batch,
        **model.param_report(), "train_hops": [1], "dataset_version": args.dataset_version, "validation_sha256": digest,
        "edge_curriculum": args.edge_curriculum, "edge_encoding": args.edge_encoding, "best_val_mean": best_val["mean"], "best_selection_score": best_score,
        "best_step": best_step, "best_val": best_val, "final_step": args.steps, "final_val": final_val,
        "train_seconds": train_seconds,
    }
    result = {**summary, "history": history, "validation": validation_history, "graph_intervention": intervention,
              "fresh_one_hop": {"seed": DIAGNOSTIC_SEED, "count": len(fresh), **fresh_score},
              "fresh_all_hops": {"seed": FRESH_ALL_HOPS_SEED, "count": len(new_rows), "count_per_hop": 256, **new_score},
              "args": metadata["args"]}
    (run / "done.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.run_root / "results.jsonl").open("a") as handle:
        handle.write(json.dumps(summary) + "\n")
    print(json.dumps({"done": args.name, "best_step": best_step, "fresh_one_hop": fresh_score["1"]}), flush=True)


if __name__ == "__main__":
    main()
