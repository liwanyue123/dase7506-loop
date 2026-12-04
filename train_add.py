"""Train one addition model. Validation accuracy is the selection metric."""
import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from addition import (
    CONTEXT, NS, VOCAB, accuracy_by_n, collate, frozen_eval_pairs, load_split,
    loss_targets, make_example, pad_example_with_zeros, scale_audit_rows, scale_audit_score, zero_pad_diagnostics,
)
from model import LoopGPT

ROOT = Path(__file__).resolve().parent


def loop_grid(trained_loops):
    return sorted({1, 2, 4, 6, trained_loops, min(24, trained_loops * 2), 12})


def parse_zero_pad_to(value):
    lengths = [int(n) for n in value.split(",")]
    if any(n not in (16, 32) for n in lengths) or len(set(lengths)) != len(lengths):
        raise argparse.ArgumentTypeError("supply distinct padding lengths from 16,32")
    return sorted(lengths)


def sample_n(rng, step, steps, curriculum, train_max_n):
    allowed = tuple(n for n in NS if n <= train_max_n)
    if not allowed:
        raise ValueError(f"no addition lengths at or below {train_max_n}")
    if not curriculum:
        return allowed[rng.randrange(len(allowed))]
    progress = step / steps
    if progress < 0.25:
        choices = (2,)
    elif progress < 0.50:
        choices = (2, 4)
    elif progress < 0.75:
        choices = (2, 4, 8)
    else:
        choices = allowed
    choices = tuple(n for n in choices if n <= train_max_n)
    return choices[rng.randrange(len(choices))]


def save_checkpoint(path, model, args, validation, selection_lengths):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "report": model.param_report(),
        "args": vars(args),
        "step": validation["step"],
        "validation": validation,
        "selection_lengths": selection_lengths,
    }, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--loops", type=int, required=True)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--inject", action="store_true")
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--train-max-n", type=int, default=32)
    parser.add_argument("--random-position-offset", action="store_true")
    parser.add_argument("--exclude-eval-pairs", action="store_true")
    parser.add_argument("--zero-pad-to", type=parse_zero_pad_to, default=[], metavar="16,32",
                        help="mix original short prompts with prompts padded to these operand counts")
    parser.add_argument("--scale-audit", action="store_true",
                        help="score final and validation-best on frozen test and n=24")
    parser.add_argument("--skip-loop-sweep", action="store_true",
                        help="omit post-training evaluation at other inference depths")
    parser.add_argument("--scratch-mode", choices=("direct", "subtotals", "placeholder"),
                        help="train and audit a paired, explicitly formatted addition experiment")
    args = parser.parse_args()
    # Read the configured output format by run name as well as by explicit CLI argument.
    # This also supports the already active queue process that predates --scratch-mode.
    if args.scratch_mode is None and (ROOT / "jobs.json").is_file():
        jobs = json.loads((ROOT / "jobs.json").read_text())
        args.scratch_mode = next((job.get("scratch_mode") for job in jobs if job["name"] == args.name), None)
    scratch = args.scratch_mode is not None
    if scratch:
        if args.scratch_mode not in ("direct", "subtotals", "placeholder"):
            parser.error("unknown scratchpad output format")
        if args.zero_pad_to or args.scale_audit:
            parser.error("scratchpad runs use their own audit and original operand counts")
        args.skip_loop_sweep = True
        from scratchpad import transform_rows
        import scratch_training as scratch_tools
    selection_lengths = [n for n in NS if n <= args.train_max_n]
    if not selection_lengths:
        parser.error("--train-max-n must include at least one supported length")
    if args.steps < 1 or args.batch < 1 or args.eval_every < 0:
        parser.error("--steps and --batch must be positive and --eval-every must be nonnegative")
    if args.zero_pad_to and max(selection_lengths) > 8:
        parser.error("zero-padding short operands requires --train-max-n 8 or smaller")

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    run = ROOT / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)
    model = LoopGPT(VOCAB, args.width, args.heads, args.layers, args.loops, CONTEXT, inject=args.inject).to(device)
    validation = load_split("validation")
    excluded_pairs = frozen_eval_pairs() if args.exclude_eval_pairs else set()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    rng = random.Random(args.seed)
    offset_rng = torch.Generator(device=device).manual_seed(args.seed) if args.random_position_offset else None
    padding_rng = random.Random(args.seed + 1000003)
    padding_choices = [None, *args.zero_pad_to]
    padding_counts = Counter()
    history = []
    scores = []
    best_val = None
    if scratch:
        protocol = {"mode": args.scratch_mode, "shared_offset_cap": scratch_tools.offset_cap(),
                    "initial_weights_sha256": scratch_tools.initial_digest(model),
                    "trace_loss_weight": 1.0 if args.scratch_mode != "direct" else 0.0}
        print(json.dumps({"run": args.name, "scratch_protocol": protocol}), flush=True)
    started = time.perf_counter()
    (ROOT / "runs" / "CURRENT").write_text(json.dumps({"name": args.name, "step": 0, "steps": args.steps}) + "\n")

    for step in range(args.steps):
        learning_rate = args.lr * min(1.0, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        examples = [
            make_example(rng, sample_n(rng, step, args.steps, args.curriculum, args.train_max_n), excluded_pairs)
            for _ in range(args.batch)
        ]
        if scratch:
            if step == 0:
                protocol["first_training_batch_sha256"] = scratch_tools.input_digest(examples)
            examples = transform_rows(examples, args.scratch_mode)
        if args.zero_pad_to:
            for i, example in enumerate(examples):
                target_n = padding_rng.choice(padding_choices)
                if target_n is None:
                    padding_counts["original"] += 1
                else:
                    examples[i] = pad_example_with_zeros(example, target_n, padding_rng)
                    padding_counts[str(target_n)] += 1
        inputs, prompt_lens = collate(examples)
        inputs = inputs.to(device)
        prompt_lens = prompt_lens.to(device)
        targets = loss_targets(inputs, prompt_lens).to(device)
        optimizer.zero_grad(set_to_none=True)
        input_ids = inputs[:, :-1]
        position_offsets = None
        if offset_rng is not None:
            max_offset = protocol["shared_offset_cap"] if scratch else CONTEXT - input_ids.shape[1]
            position_offsets = torch.randint(
                max_offset + 1, (args.batch,), generator=offset_rng, device=device
            )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(input_ids, position_offsets=position_offsets).float()
            if scratch:
                loss = scratch_tools.objective(logits, targets, prompt_lens, args.scratch_mode)
            else:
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
            if scratch:
                accuracy = scratch_tools.validation_accuracy(model, validation, args.scratch_mode)
            else:
                accuracy = accuracy_by_n(model, validation)
            accuracy["step"] = step + 1
            accuracy["selection_score"] = sum(accuracy[str(n)] for n in selection_lengths) / len(selection_lengths)
            scores.append(accuracy)
            if args.scale_audit or scratch:
                prefix = "scratch" if scratch else "scale"
                progress = {"name": args.name, "samples_seen": (step + 1) * args.batch, "validation": accuracy}
                temporary = run / f"{prefix}_progress.tmp"
                temporary.write_text(json.dumps(progress) + "\n")
                temporary.replace(run / f"{prefix}_progress.json")
            print(json.dumps({"run": args.name, "accuracy": accuracy}), flush=True)
            if best_val is None or accuracy["selection_score"] > best_val["selection_score"]:
                best_val = accuracy
                save_checkpoint(run / "best.pt", model, args, best_val, selection_lengths)

    final_val = scores[-1]
    save_checkpoint(run / "final.pt", model, args, final_val, selection_lengths)
    training_and_validation_seconds = time.perf_counter() - started
    if args.scale_audit or scratch:
        audit_rows, sources = scale_audit_rows()
        if scratch:
            final_audit = scratch_tools.evaluate(model, audit_rows, args.scratch_mode)
            final_audit.update(step=final_val["step"], samples_seen=final_val["step"] * args.batch)
            confirmation_rows, confirmation_sources = scratch_tools.confirmation_rows(audit_rows)
            confirmation = scratch_tools.evaluate(model, confirmation_rows, args.scratch_mode)
            confirmation.update(step=final_val["step"], sources=confirmation_sources)
        else:
            final_audit = scale_audit_score(model, audit_rows, final_val["step"], args.batch)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True)["model"])
    extrapolate = []
    trained_loops = model.loops
    eval_loops = [] if args.skip_loop_sweep else loop_grid(trained_loops)
    for loops in eval_loops:
        model.loops = loops
        accuracy = accuracy_by_n(model, validation)
        accuracy["loops"] = loops
        extrapolate.append(accuracy)
        print(json.dumps({"run": args.name, "extrapolate": accuracy}), flush=True)
    model.loops = trained_loops
    result = {
        "task": "addition",
        "name": args.name,
        "seed": args.seed,
        "train_seconds": time.perf_counter() - started,
        "steps": args.steps,
        "batch": args.batch,
        **model.param_report(),
        "train_max_n": args.train_max_n,
        "curriculum": args.curriculum,
        "random_position_offset": args.random_position_offset,
        "exclude_eval_pairs": args.exclude_eval_pairs,
        "excluded_pair_count": len(excluded_pairs),
        "selection_lengths": selection_lengths,
        "best_selection_score": best_val["selection_score"],
        "best_val_mean": best_val["mean"],
        "best_val": best_val,
        "best_step": best_val["step"],
        "final_val": final_val,
        "final_step": final_val["step"],
        "extrapolate_checkpoint": "best.pt" if extrapolate else None,
        "validation": scores,
        "extrapolate": extrapolate,
        "history": history,
    }
    if args.scale_audit:
        best_audit = final_audit if best_val["step"] == final_val["step"] else scale_audit_score(
            model, audit_rows, best_val["step"], args.batch
        )
        result["samples_seen"] = args.batch * args.steps
        result["scale_audit"] = {"sources": sources, "best": best_audit, "final": final_audit}
        result["train_seconds"] = training_and_validation_seconds
        print(json.dumps({"run": args.name, "scale_audit": result["scale_audit"]}), flush=True)
    if scratch:
        best_audit = final_audit
        if best_val["step"] != final_val["step"]:
            best_audit = scratch_tools.evaluate(model, audit_rows, args.scratch_mode)
            best_audit.update(step=best_val["step"], samples_seen=best_val["step"] * args.batch)
        result["scratch_mode"] = args.scratch_mode
        result["scratch_protocol"] = protocol
        result["scratch_audit"] = {"sources": sources, "final": final_audit, "best": best_audit,
                                   "confirmation_final": confirmation}
        result["samples_seen"] = args.batch * args.steps
        result["train_seconds"] = training_and_validation_seconds
    if args.zero_pad_to:
        result["zero_pad_to"] = args.zero_pad_to
        result["zero_pad_training_counts"] = dict(padding_counts)
        result["zero_pad_validation"] = zero_pad_diagnostics(model, validation, args.zero_pad_to)
        print(json.dumps({"run": args.name, "zero_pad_validation": result["zero_pad_validation"]}), flush=True)
    temporary_result = run / "done.tmp"
    temporary_result.write_text(json.dumps(result, indent=2) + "\n")
    temporary_result.replace(run / "done.json")
    summary = {key: value for key, value in result.items() if key not in ("history", "validation", "extrapolate")}
    with (ROOT / "runs" / "results.jsonl").open("a") as handle:
        handle.write(json.dumps(summary) + "\n")
    print(json.dumps({"done": args.name, "best_selection_score": best_val["selection_score"]}), flush=True)


if __name__ == "__main__":
    main()
