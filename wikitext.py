"""WikiText-2 loading and the course bits-per-byte scorer.

The text, tokenizer, and windowing match DASE7506 MP1 so validation BPB
can be read next to the course baseline of about 2.10.
"""
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parent / "course_data"
CONTEXT = 256
VOCAB = 2048


def load_split(split):
    raw = (DATA / f"wikitext_{split}.txt").read_bytes()
    tokenizer = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    ids = tokenizer.encode(raw.decode("utf-8")).ids
    return torch.tensor(ids, dtype=torch.long), len(raw)


def windows(tokens, batch_size=32, context=CONTEXT):
    for start in range(0, len(tokens) - 1, context * batch_size):
        chunks = [
            tokens[i:min(i + context + 1, len(tokens))]
            for i in range(start, min(start + context * batch_size, len(tokens) - 1), context)
        ]
        inputs = torch.zeros(len(chunks), context, dtype=torch.long)
        targets = torch.full_like(inputs, -100)
        for row, chunk in enumerate(chunks):
            inputs[row, :len(chunk) - 1] = chunk[:-1]
            targets[row, :len(chunk) - 1] = chunk[1:]
        yield inputs, targets


@torch.no_grad()
def bits_per_byte(model, tokens, byte_count, batch_size=32):
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    nll = 0.0
    count = 0
    for inputs, targets in windows(tokens, batch_size):
        inputs = inputs.to(device)
        targets = targets.to(device)
        logp = torch.log_softmax(model(inputs).float(), dim=-1)
        losses = -logp.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        losses = losses.masked_fill(targets == -100, 0)
        nll += losses.double().sum().item()
        count += (targets != -100).sum().item()
    model.train(was_training)
    return {
        "bpb": nll / math.log(2) / byte_count,
        "token_ppl": math.exp(nll / count),
        "targets": count,
        "utf8_bytes": byte_count,
    }
