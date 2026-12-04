"""Train one WikiText-2 loop comparison and write runs/<name>/done.json."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from model import LoopGPT
from wikitext import CONTEXT, VOCAB, bits_per_byte, load_split

ROOT = Path(__file__).resolve().parent


def loop_grid(nominal_loops, cycle=()):
    return sorted({1, nominal_loops, min(24, nominal_loops * 2), 12, *cycle})


def parse_loop_cycle(text):
    try:
        cycle = [int(item) for item in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("expected comma-separated positive integers") from None
    if min(cycle) < 1:
        raise argparse.ArgumentTypeError("loop depths must be positive")
    return cycle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--loops", type=int, required=True)
    parser.add_argument("--train-loop-cycle", type=parse_loop_cycle, default=[],
                        help="shuffle these loop counts each cycle; their average must equal --loops")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--inject", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.eval_every < 0:
        parser.error("--steps must be positive and --eval-every must be nonnegative")
    if args.train_loop_cycle:
        cycle_length = len(args.train_loop_cycle)
        if args.steps % cycle_length or sum(args.train_loop_cycle) != args.loops * cycle_length:
            parser.error("use complete training cycles with an average depth equal to --loops")

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    run = ROOT / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)
    model = LoopGPT(VOCAB, args.width, args.heads, args.layers, args.loops, CONTEXT, inject=args.inject).to(device)
    train_tokens, _ = load_split("train")
    valid_tokens, valid_bytes = load_split("validation")
    train_tokens = train_tokens.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    loop_rng = random.Random(args.seed)
    cycle = args.train_loop_cycle.copy()
    steps_by_loop = dict.fromkeys(sorted(set(cycle or [args.loops])), 0)
    history = []
    validation = []
    best_val = None
    window_positions = torch.arange(CONTEXT + 1, device=device)
    n_starts = len(train_tokens) - CONTEXT
    if n_starts < 1:
        raise ValueError(f"training split needs at least {CONTEXT + 1} tokens")
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    train_started = started
    optimization_seconds = 0.0
    (ROOT / "runs" / "CURRENT").write_text(json.dumps({"name": args.name, "step": 0, "steps": args.steps}) + "\n")

    for step in range(args.steps):
        if cycle:
            cycle_index = step % len(cycle)
            if cycle_index == 0:
                loop_rng.shuffle(cycle)
            model.loops = cycle[cycle_index]
        learning_rate = args.lr * min(1.0, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        starts = torch.randint(n_starts, (args.batch,), generator=generator)
        batch = train_tokens[starts[:, None].to(device) + window_positions]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(batch[:, :-1]).flatten(0, 1).float(), batch[:, 1:].flatten())
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        steps_by_loop[model.loops] += 1
        if (step + 1) % 100 == 0 or step + 1 == args.steps:
            row = {"step": step + 1, "loops": model.loops, "loss": loss.item(),
                   "seconds": time.perf_counter() - started}
            history.append(row)
            print(json.dumps({"run": args.name, **row}), flush=True)
            (ROOT / "runs" / "CURRENT").write_text(json.dumps({"name": args.name, **row}) + "\n")
        if step + 1 == args.steps or (args.eval_every and (step + 1) % args.eval_every == 0):
            torch.cuda.synchronize(device)
            optimization_seconds += time.perf_counter() - train_started
            model.loops = args.loops
            score = bits_per_byte(model, valid_tokens, valid_bytes)
            score["step"] = step + 1
            score["loops"] = model.loops
            if not math.isfinite(score["bpb"]):
                raise RuntimeError(f"non-finite validation BPB at step {step + 1}")
            validation.append(score)
            print(json.dumps({"run": args.name, "validation": score}), flush=True)
            if best_val is None or score["bpb"] < best_val["bpb"]:
                best_val = score
                torch.save({"model": model.state_dict(), "report": model.param_report(), "args": vars(args),
                            "step": step + 1, "validation": score}, run / "best.pt")
            torch.cuda.synchronize(device)
            train_started = time.perf_counter()

    final_val = validation[-1]
    torch.save({"model": model.state_dict(), "report": model.param_report(), "args": vars(args),
                "step": args.steps, "validation": final_val}, run / "final.pt")
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True)["model"])
    extrapolate = []
    extrapolate_loops = loop_grid(args.loops, cycle)
    for loops in extrapolate_loops:
        model.loops = loops
        score = bits_per_byte(model, valid_tokens, valid_bytes)
        score["loops"] = loops
        extrapolate.append(score)
        print(json.dumps({"run": args.name, "extrapolate": score}), flush=True)
    model.loops = args.loops
    train_block_applications = args.layers * sum(loops * count for loops, count in steps_by_loop.items())
    result = {
        "task": "wikitext",
        "name": args.name,
        "seed": args.seed,
        "train_seconds": time.perf_counter() - started,
        "optimization_seconds": optimization_seconds,
        "timing": "train_seconds includes validation, checkpoints and the loop sweep. optimization_seconds excludes them.",
        "steps": args.steps,
        "batch": args.batch,
        "tokens_seen": args.steps * args.batch * CONTEXT,
        "train_loop_cycle": args.train_loop_cycle,
        "train_steps_by_loops": steps_by_loop,
        "train_block_applications": train_block_applications,
        "train_block_token_applications": train_block_applications * args.batch * CONTEXT,
        **model.param_report(),
        "best_val": best_val,
        "best_step": best_val["step"],
        "best_val_bpb": best_val["bpb"],
        "final_val": final_val,
        "final_step": final_val["step"],
        "final_val_bpb": final_val["bpb"],
        "validation": validation,
        "extrapolate_checkpoint": "best.pt",
        "extrapolate_loops": extrapolate_loops,
        "extrapolate": extrapolate,
        "history": history,
    }
    (run / "done.json").write_text(json.dumps(result, indent=2) + "\n")
    with (ROOT / "runs" / "results.jsonl").open("a") as handle:
        keys = ("task", "name", "seed", "layers", "loops", "block_applications", "parameters",
                "block_parameters", "inject", "best_val", "best_step", "best_val_bpb",
                "final_val", "final_step", "final_val_bpb", "train_seconds", "optimization_seconds",
                "train_loop_cycle", "train_steps_by_loops", "train_block_applications",
                "train_block_token_applications", "extrapolate_loops")
        handle.write(json.dumps({key: result[key] for key in keys}) + "\n")
    print(json.dumps({"done": args.name, "best_val_bpb": best_val["bpb"]}), flush=True)


if __name__ == "__main__":
    main()
