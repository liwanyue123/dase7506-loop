"""Structured pointer memory: one shared learned cross-attention reader and a learned eight-round mixture."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

import induction
from induction import HOPS, NODES, graph_intervention, load_split_with_hash, make_example

ROOT = Path(__file__).resolve().parent
ROUNDS = 8
FRESH_SEED = 482901
NODE_COUNT = len(NODES)
HOP_INDEX = {induction.STOI[induction.HOP_CHAR[h]]: i for i, h in enumerate(HOPS)}


def batch_tensors(rows, device):
    # Read all model inputs from the prompt. Only the loss/evaluator receives the following symbol.
    prompts = torch.tensor([r["ids"][:r["prompt_len"]] for r in rows], device=device)
    edge_end = 3 * NODE_COUNT
    sources = prompts[:, :edge_end:3]
    targets = prompts[:, 1:edge_end:3]
    starts = prompts[:, edge_end + 1]
    hop_ids = torch.tensor([HOP_INDEX[r["ids"][r["prompt_len"] - 1]] for r in rows], device=device)
    gold = torch.tensor([r["ids"][r["prompt_len"]] for r in rows], device=device)
    return sources, targets, starts, hop_ids, gold


class PointerMemory(nn.Module):
    def __init__(self, width, state_feedback):
        super().__init__()
        self.state_feedback = state_feedback
        self.node = nn.Embedding(NODE_COUNT, width)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.classifier = nn.Linear(width, NODE_COUNT)
        # Every query starts with a uniform mixture over all rounds, independent of hop count.
        self.selector = nn.Parameter(torch.zeros(len(HOPS), ROUNDS))

    def read(self, sources, targets, starts, rounds=ROUNDS):
        keys = self.key(self.node(sources))
        values = self.value(self.node(targets))
        state = self.node(starts)
        predictions = []
        for _ in range(rounds):
            q = self.query(state)
            scores = torch.bmm(keys, q.unsqueeze(-1)).squeeze(-1) / math.sqrt(q.size(-1))
            retrieved = torch.bmm(scores.softmax(-1)[:, None], values).squeeze(1)
            hidden = self.out(retrieved)
            logits = self.classifier(hidden)
            predictions.append(logits)
            if self.state_feedback == "soft":
                state = logits.softmax(-1) @ self.node.weight
            else:
                state = hidden
        return torch.stack(predictions, dim=1)

    def forward(self, sources, targets, starts, hop_ids):
        logits = self.read(sources, targets, starts)
        log_weights = self.selector[hop_ids].log_softmax(-1)
        log_probs = torch.logsumexp(logits.log_softmax(-1) + log_weights.unsqueeze(-1), dim=1)
        return log_probs, logits[:, 0]

    def report(self):
        block_parameters = sum(layer.weight.numel() for layer in (self.query, self.key, self.value, self.out))
        return {"architecture": "structured_pointer_memory", "state_feedback": self.state_feedback,
                "width": self.node.embedding_dim, "layers": 1, "loops": ROUNDS, "heads": 1,
                "block_applications": ROUNDS, "block_parameters": block_parameters,
                "parameters": sum(p.numel() for p in self.parameters()),
                "selector_parameters": self.selector.numel(), "inject": False}

    def selector_weights(self):
        return dict(zip(map(str, HOPS), self.selector.detach().softmax(-1).cpu().tolist()))


@torch.inference_mode()
def evaluate(model, rows, device, intervention=False):
    predictions, first_round = [], []
    nll = 0.
    for start in range(0, len(rows), 128):
        sources, targets, starts, hop_ids, gold = batch_tensors(rows[start:start + 128], device)
        log_probs, first = model(sources, targets, starts, hop_ids)
        nll += F.nll_loss(log_probs, gold, reduction="sum").item()
        predictions.extend(log_probs.argmax(-1).tolist())
        first_round.extend(first.argmax(-1).tolist())

    def score(guesses):
        counts = {str(h): {"correct": 0, "total": 0} for h in HOPS}
        for row, guess in zip(rows, guesses):
            c = counts[str(row["hops"])]
            c["correct"] += int(guess == row["ids"][row["prompt_len"]])
            c["total"] += 1
        rates = {h: c["correct"] / c["total"] for h, c in counts.items() if c["total"]}
        return {**rates, "mean": sum(rates.values()) / len(rates), "counts": counts}

    result = score(predictions)
    result["nll"] = nll / len(rows)
    result["forced_first_round"] = score(first_round)
    if intervention:
        result["graph_intervention"] = graph_intervention(rows, predictions)
    return result


def write_checkpoint(path, model, args, metadata, score):
    tmp = path.with_suffix(".tmp")
    torch.save({"args": vars(args), "report": model.report(), "model": model.state_dict(),
                "step": score["step"], "validation": score, **metadata}, tmp)
    tmp.replace(path)


def reader_hash(model):
    digest = sha256()
    for name, parameter in model.named_parameters():
        if name != "selector":
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--state-feedback", choices=("soft", "hidden"), required=True)
    parser.add_argument("--steps", type=int, default=800, help="total reader and selector optimization steps")
    parser.add_argument("--reader-steps", type=int, default=400)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lr", type=float, default=.006, help="one-hop reader learning rate")
    parser.add_argument("--selector-lr", type=float, default=.08)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not 0 < args.reader_steps < args.steps:
        parser.error("choose 0 < --reader-steps < --steps")
    if min(args.width, args.batch, args.lr, args.selector_lr) <= 0 or args.eval_every < 0:
        parser.error("use positive widths, batch size and learning rates, and a nonnegative evaluation interval")

    if args.device == "cpu":
        torch.set_num_threads(1)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = PointerMemory(args.width, args.state_feedback).to(device)
    reader_params = [p for n, p in model.named_parameters() if n != "selector"]
    reader_opt = torch.optim.AdamW(reader_params, lr=args.lr)
    selector_opt = torch.optim.Adam([model.selector], lr=args.selector_lr)
    val, val_hash = load_split_with_hash("validation", "v3")
    metadata = {"dataset_version": "v3", "validation_sha256": val_hash,
                "generator_sha256": sha256(Path(induction.__file__).read_bytes()).hexdigest(),
                "train_hops": list(HOPS), "reader_train_hops": [1], "reader_steps": args.reader_steps,
                "selector_steps": args.steps - args.reader_steps, "reader_frozen_for_selector": True,
                "metric": "answer_node_accuracy", "selection_metric": "mean accuracy then lower node NLL",
                "training_seed": args.seed, "initial_reader_sha256": reader_hash(model)}
    run = ROOT / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    validation, history = [], []
    best = None
    data_hash = sha256()
    for step in range(1, args.steps + 1):
        warmup = step <= args.reader_steps
        if step == args.reader_steps + 1:
            metadata["frozen_reader_sha256"] = reader_hash(model)
            metadata["reader_training_stream_sha256"] = data_hash.hexdigest()
            for p in reader_params:
                p.requires_grad_(False)
        rows = [make_example(rng, 1 if warmup else rng.choice(HOPS), "v3") for _ in range(args.batch)]
        data_hash.update(("\n".join(r["text"] for r in rows) + "\n").encode())
        sources, targets, starts, hop_ids, gold = batch_tensors(rows, device)
        if warmup:
            loss = F.cross_entropy(model.read(sources, targets, starts, rounds=1)[:, 0], gold)
            optimizer = reader_opt
        else:
            log_probs, _ = model(sources, targets, starts, hop_ids)
            loss = F.nll_loss(log_probs, gold)
            optimizer = selector_opt
        optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step in (1, args.reader_steps, args.steps):
            row = {"step": step, "steps": args.steps, "stage": "reader" if warmup else "selector",
                   "loss": loss.item(), "seconds": time.perf_counter() - started}
            history.append(row)
            print(json.dumps({"run": args.name, **row}), flush=True)
            (run.parent / "CURRENT").write_text(json.dumps({"name": args.name, **row}) + "\n")
        if not warmup and (step == args.steps or (args.eval_every and step % args.eval_every == 0)):
            score = evaluate(model, val, device)
            score["step"] = step
            validation.append(score)
            print(json.dumps({"run": args.name, "step": step, "validation_mean": score["mean"]}), flush=True)
            if best is None or (score["mean"], -score["nll"]) > (best["mean"], -best["nll"]):
                best = score
                write_checkpoint(run / "best.pt", model, args, metadata, best)

    final = validation[-1]
    write_checkpoint(run / "final.pt", model, args, metadata, final)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True)["model"])
    best_intervention = evaluate(model, val, device, intervention=True)["graph_intervention"]
    fresh_rng = random.Random(FRESH_SEED)
    fresh_rows = [make_example(fresh_rng, h, "v3") for h in HOPS for _ in range(256)]
    fresh = evaluate(model, fresh_rows, device, intervention=True)
    fresh_hash = sha256(("\n".join(r["text"] for r in fresh_rows) + "\n").encode()).hexdigest()
    result = {"task": "pointer_memory", "name": args.name, "seed": args.seed, "steps": args.steps,
              "batch": args.batch, **model.report(), **metadata, "best_step": best["step"],
              "best_val": best, "best_val_mean": best["mean"], "best_selection_score": best["mean"],
              "final_step": args.steps, "final_val": final, "validation": validation, "history": history,
              "train_seconds": time.perf_counter() - started, "graph_intervention": best_intervention,
              "diagnostic_checkpoint": "best.pt", "selector_weights": model.selector_weights(),
              "fresh_seed": FRESH_SEED, "fresh_sha256": fresh_hash, "fresh": fresh,
              "training_stream_sha256": data_hash.hexdigest()}
    tmp = run / "done.tmp"
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(run / "done.json")
    summary = {k: v for k, v in result.items() if k not in ("history", "validation", "fresh", "graph_intervention")}
    with (run.parent / "results.jsonl").open("a") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps({"done": args.name, "validation": best["mean"], "fresh": fresh["mean"]}), flush=True)


if __name__ == "__main__":
    main()
