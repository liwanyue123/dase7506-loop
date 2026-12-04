"""Training and evaluation utilities for the three paired addition output formats."""
import hashlib
import random

import torch
from torch.nn import functional as F

from addition import CONTEXT, NS, load_split, make_example
from scratch_decode import greedy
from scratchpad import audit, trace_length


def offset_cap():
    n = max(NS)
    max_suffix = trace_length(n, "subtotals") + len(str(n * 999)) + 1
    return CONTEXT - (4 * n + max_suffix)


def objective(logits, targets, prompt_lens, mode):
    """Give the final sum the same CE coefficient in each arm; supervise the prefix separately."""
    if mode == "direct":
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)
    # A three-digit operand and its following '+' or '=' occupy four characters.
    n = prompt_lens // 4
    prefix_sizes = torch.where(n > 4, 5 * (n // 4), 0)
    positions = torch.arange(targets.size(1), device=targets.device)
    before_answer = positions[None, :] < (prompt_lens + prefix_sizes - 1)[:, None]
    scored = targets.ne(-100)
    traces = scored & before_answer
    answers = scored & ~before_answer
    ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100,
                         reduction="none").view_as(targets)
    return (ce * answers).sum() / answers.sum().clamp_min(1) + (ce * traces).sum() / traces.sum().clamp_min(1)


def initial_digest(model):
    digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def input_digest(rows):
    return hashlib.sha256("".join(x["text"] + "\n" for x in rows).encode()).hexdigest()


def evaluate(model, rows, mode):
    return audit(model, rows, mode, greedy=greedy)


def validation_accuracy(model, rows, mode):
    result = evaluate(model, rows, mode)
    acc = {n: entry["accuracy"] for n, entry in result["by_n"].items()}
    acc["mean"] = sum(acc.values()) / len(acc)
    return acc

def confirmation_rows(primary_rows):
    """Predeclared fresh 24/32-operand questions, independent of the sample used in past reports."""
    seeds = {24: 6247101, 32: 6327101}
    known = {r["text"] for r in primary_rows}
    known.update(r["text"] for r in load_split("validation"))
    development_rng = random.Random(593024131)
    known.update(make_example(development_rng, 24)["text"] for _ in range(256))
    rows = []
    sources = {}
    for n, seed in seeds.items():
        rng = random.Random(seed)
        group = [make_example(rng, n) for _ in range(256)]
        texts = {r["text"] for r in group}
        if len(texts) != 256 or texts & known:
            raise ValueError("confirmation examples overlap")
        known.update(texts)
        rows.extend(group)
        sources[str(n)] = {"seed": seed, "count": len(group), "text_sha256": input_digest(group)}
    return rows, sources
