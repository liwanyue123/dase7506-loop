"""n-ary 3-digit addition, generated on the fly.

A sample looks like 315+120+045+824=1304$. Loss is only on the sum and the
end marker. Operand counts are mixed over {2, 4, 8, 16, 32}.
"""
import hashlib
import json
import random
from pathlib import Path

import torch

CHARS = "0123456789+=$"
PAD = len(CHARS)
VOCAB = PAD + 1
STOI = {char: index for index, char in enumerate(CHARS)}
END = STOI["$"]
NS = (2, 4, 8, 16, 32)
CONTEXT = 192
ROOT = Path(__file__).resolve().parent
SPLIT_DIR = ROOT / "addition_splits"


def encode(text):
    return [STOI[char] for char in text]


def decode(ids):
    chars = []
    for index in ids:
        if index == PAD:
            break
        if index == END:
            chars.append("$")
            break
        chars.append(CHARS[index])
    return "".join(chars)


def make_example(rng, n, excluded_pairs=()):
    values = [rng.randrange(1000) for _ in range(n)]
    if n == 2 and excluded_pairs:
        while tuple(sorted(values)) in excluded_pairs:
            values = [rng.randrange(1000) for _ in range(n)]
    prompt = "+".join(f"{value:03d}" for value in values) + "="
    answer = str(sum(values)) + "$"
    ids = encode(prompt + answer)
    if len(ids) > CONTEXT:
        raise RuntimeError(f"example length {len(ids)} exceeds context {CONTEXT}")
    return {"n": n, "ids": ids, "prompt_len": len(prompt), "text": prompt + answer}


def pad_example_with_zeros(example, target_n, rng):
    """Insert 000 into uniformly sampled free slots, preserving operand order and the answer."""
    original_n = example["n"]
    if target_n == original_n:
        return example
    if target_n < original_n:
        raise ValueError("target_n must be at least the original number of operands")
    operands, answer = example["text"].split("=")
    displayed = ["000"] * target_n
    slots = sorted(rng.sample(range(target_n), original_n))
    for slot, operand in zip(slots, operands.split("+")):
        displayed[slot] = operand
    prompt = "+".join(displayed) + "="
    text = prompt + answer
    if len(text) > CONTEXT:
        raise ValueError(f"padded example length {len(text)} exceeds context {CONTEXT}")
    return {"n": target_n, "ids": encode(text), "prompt_len": len(prompt), "text": text}


def generate_split(path, count_per_n, seed):
    rng = random.Random(seed)
    rows = []
    for n in NS:
        for _ in range(count_per_n):
            example = make_example(rng, n)
            rows.append({"n": example["n"], "text": example["text"], "prompt_len": example["prompt_len"]})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def ensure_splits():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, seed in (("validation", 1000), ("test", 2000)):
        path = SPLIT_DIR / f"{name}.jsonl"
        if not path.exists():
            generate_split(path, 256, seed)
        paths[name] = path
    return paths


def load_split(name):
    path = ensure_splits()[name]
    rows = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        row["ids"] = encode(row["text"])
        rows.append(row)
    return rows


def frozen_eval_pairs():
    """Collect unordered two-operand prompts from both frozen evaluation splits."""
    pairs = set()
    for path in ensure_splits().values():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["n"] == 2:
                prompt = row["text"].split("=", 1)[0]
                pairs.add(tuple(sorted(map(int, prompt.split("+")))))
    return pairs


def collate(examples):
    length = max(len(example["ids"]) for example in examples)
    inputs = torch.full((len(examples), length), PAD, dtype=torch.long)
    prompt_lens = torch.empty(len(examples), dtype=torch.long)
    for row, example in enumerate(examples):
        ids = example["ids"]
        inputs[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        prompt_lens[row] = example["prompt_len"]
    return inputs, prompt_lens


def loss_targets(inputs, prompt_lens):
    targets = inputs[:, 1:].clone()
    positions = torch.arange(targets.shape[1], device=inputs.device).unsqueeze(0)
    targets = targets.masked_fill(positions < (prompt_lens.unsqueeze(1) - 1), -100)
    targets = targets.masked_fill(inputs[:, 1:] == PAD, -100)
    return targets


@torch.no_grad()
def exact_counts_by_n(model, rows):
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    buckets = {}
    for row in rows:
        buckets.setdefault(row["n"], []).append(row)
    correct = {n: 0 for n in buckets}
    total = {n: 0 for n in buckets}
    for n, group in buckets.items():
        for start in range(0, len(group), 64):
            batch = group[start:start + 64]
            prompts = torch.tensor([row["ids"][:row["prompt_len"]] for row in batch], dtype=torch.long, device=device)
            gold = [row["ids"][row["prompt_len"]:] for row in batch]
            ids = prompts
            finished = torch.zeros(len(batch), dtype=torch.bool, device=device)
            generated = []
            for _ in range(6):
                nxt = model(ids)[:, -1].argmax(-1)
                nxt = torch.where(finished, torch.full_like(nxt, END), nxt)
                generated.append(nxt)
                finished = finished | (nxt == END)
                ids = torch.cat([ids, nxt.unsqueeze(1)], dim=1)
                if bool(finished.all()):
                    break
            pred = torch.stack(generated, dim=1).tolist()
            for index, tokens in enumerate(pred):
                if END in tokens:
                    tokens = tokens[:tokens.index(END) + 1]
                correct[n] += int(tokens == gold[index])
                total[n] += 1
    model.train(was_training)
    return {
        str(n): {"correct": correct[n], "total": total[n], "accuracy": correct[n] / total[n]}
        for n in sorted(buckets)
    }


def accuracy_by_n(model, rows):
    per_n = {n: entry["accuracy"] for n, entry in exact_counts_by_n(model, rows).items()}
    if not per_n:
        raise ValueError("accuracy requires at least one example with a supported length")
    per_n["mean"] = sum(per_n.values()) / len(per_n)
    return per_n


def zero_pad_diagnostics(model, validation, target_lengths=(16, 32)):
    seed = 271828
    source = [row for row in validation if row["n"] == 8]
    if not source:
        raise ValueError("zero-padding diagnostics require eight-operand validation examples")
    rows = list(source)
    for n in target_lengths:
        rng = random.Random(seed + n)
        rows.extend(pad_example_with_zeros(row, n, rng) for row in source)
    return {"source_n": 8, "seed": seed, "by_n": exact_counts_by_n(model, rows)}


def scale_audit_rows():
    """Frozen test lengths plus a separate, reproducible set of genuine 24-operand sums."""
    test_rows = load_split("test")
    seed = 240173
    rng = random.Random(seed)
    extra = [make_example(rng, 24) for _ in range(256)]
    # Hash the canonical prompt+answer lines of the generated set; hash the frozen test file as stored.
    text = "".join(row["text"] + "\n" for row in extra)
    sources = {
        "test": {"file": "addition_splits/test.jsonl", "lengths": list(NS), "count": len(test_rows),
                 "sha256": hashlib.sha256((SPLIT_DIR / "test.jsonl").read_bytes()).hexdigest()},
        "n24": {"seed": seed, "length": 24, "count": len(extra),
                "text_lines_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()},
    }
    return test_rows + extra, sources


def scale_audit_score(model, rows, step, batch):
    return {"step": step, "samples_seen": step * batch, "by_n": exact_counts_by_n(model, rows)}
