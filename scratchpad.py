"""Encode and greedily audit four-operand subtotal traces for the original addition tasks."""
from collections import Counter, defaultdict
from functools import lru_cache
import re
import time

import torch

from addition import CHARS, CONTEXT, END, encode

MODES = ("direct", "subtotals", "placeholder")
INTEGER = re.compile(r"(?:0|[1-9][0-9]*)\Z")


@lru_cache(maxsize=128)
def trace_length(n, mode):
    """Number of inserted suffix tokens before the canonical decimal final answer."""
    if mode not in MODES:
        raise ValueError(f"unsupported scratchpad mode {mode!r}")
    if n < 1:
        raise ValueError("operand count must be positive")
    if mode == "direct" or n <= 4:
        return 0
    if n < 8 or n % 4:
        raise ValueError(f"cannot form complete groups of four from n={n}")
    return 5 * (n // 4)


def generation_limit(n, mode):
    return trace_length(n, mode) + len(str(n * 999)) + 1  # Includes '$'.


def _subtotals(prompt):
    operands = list(map(int, prompt[:-1].split("+")))
    return [f"{sum(operands[i:i + 4]):04d}" for i in range(0, len(operands), 4)]


@lru_cache(maxsize=32)
def _placeholder(n):
    text = "+".join(["0000"] * (n // 4)) + "="
    return text, encode(text)


def transform_rows(examples, mode):
    """Keep the prompt and its boundary, inserting supervision only after the original '='."""
    if mode not in MODES:
        raise ValueError(f"unsupported scratchpad mode {mode!r}")
    if mode == "direct":
        return examples if isinstance(examples, list) else list(examples)
    result = []
    for row in examples:
        n = row["n"]
        width = trace_length(n, mode)
        if not width:
            result.append(row)
            continue
        ids, text, pos = row["ids"], row["text"], row["prompt_len"]
        if len(ids) + width > CONTEXT:
            raise ValueError(f"n={n} trace exceeds context {CONTEXT}")
        if mode == "placeholder":
            prefix, prefix_ids = _placeholder(n)
        else:
            prefix = "+".join(_subtotals(text[:pos])) + "="
            prefix_ids = encode(prefix)
        result.append({**row, "text": text[:pos] + prefix + text[pos:],
                       "ids": ids[:pos] + prefix_ids + ids[pos:]})
    return result


def greedy_uncached(model, prompts, max_new_tokens, end_token):
    ids = prompts
    emitted = []
    done = torch.zeros(len(prompts), dtype=torch.bool, device=prompts.device)
    for _ in range(max_new_tokens):
        next_token = model(ids)[:, -1].argmax(-1)
        next_token = torch.where(done, end_token, next_token)
        emitted.append(next_token)
        done |= next_token == end_token
        if done.all():
            break
        ids = torch.cat((ids, next_token[:, None]), dim=1)
    return torch.stack(emitted, dim=1)


def _observe(row, tokens, mode, tally, first_semantic_error, first_target_error):
    if END in tokens:
        tokens = tokens[:tokens.index(END) + 1]
    tally["generated_tokens"] += len(tokens)
    # Preserve invalid tokens in the trace rather than accepting a truncated prediction.
    output = "".join(CHARS[t] if 0 <= t < len(CHARS) else "?" for t in tokens)
    gold_final = row["text"][row["prompt_len"]:]
    n = row["n"]
    traced = bool(trace_length(n, mode))

    final_text = output.rsplit("=", 1)[-1]
    answer_right = (final_text if traced else output) == gold_final
    valid_final = final_text.endswith("$") and INTEGER.fullmatch(final_text[:-1]) is not None
    expected_prefix = ""
    if traced:
        truth = _subtotals(row["text"][:row["prompt_len"]])
        target = truth if mode == "subtotals" else ["0000"] * len(truth)
        expected_prefix = "+".join(target) + "="
        body, separator, _ = output.partition("=")
        slots = body.split("+")
        prefix_ok = bool(separator) and output.count("=") == 1 and len(slots) == len(truth) and all(
            len(s) == 4 and s.isascii() and s.isdecimal() for s in slots
        )
        for gold_slots, histogram, key in ((truth, first_semantic_error, "all_subtotals_correct"),
                                           (target, first_target_error, "target_prefix_correct")):
            if prefix_ok:
                first = next((str(i) for i, (a,b) in enumerate(zip(slots,gold_slots), 1) if a != b), "all_correct")
            else:
                first = "malformed"
            histogram[first] += 1
            tally[key] += first == "all_correct"
    else:
        prefix_ok = "=" not in output
    valid = prefix_ok and valid_final
    tally["correct"] += answer_right
    tally["answer_only_correct"] += answer_right
    tally["structured_answer_correct"] += valid and answer_right
    tally["format_valid"] += valid
    tally["full_trace_correct"] += output == expected_prefix + gold_final


def _summarize(n, mode, tally, count, seconds, first_semantic_error, first_target_error):
    traced = bool(trace_length(n, mode))
    stats = {"total": count}
    for key, rate in (("correct", "accuracy"), ("answer_only_correct", "answer_only_accuracy"),
                      ("structured_answer_correct", "structured_answer_accuracy"),
                      ("full_trace_correct", "full_trace_accuracy"), ("format_valid", "format_accuracy"),
                      ("all_subtotals_correct", "all_subtotals_accuracy"), ("target_prefix_correct", "target_prefix_accuracy")):
        applies = traced or key not in ("all_subtotals_correct", "target_prefix_correct")
        stats[key] = tally[key] if applies else None
        stats[rate] = tally[key] / count if applies else None
    labels = [str(i + 1) for i in range(n // 4)] + ["all_correct", "malformed"]
    stats.update(
        first_subtotal_error={k: first_semantic_error[k] for k in labels} if traced else None,
        first_target_prefix_error={k: first_target_error[k] for k in labels} if traced else None,
        seconds=seconds, generated_tokens=tally["generated_tokens"], decoder_token_slots=tally["decoder_token_slots"],
        tokens_per_second=tally["generated_tokens"] / seconds if seconds else None,
        max_new_tokens=generation_limit(n, mode),
    )
    return stats


@torch.inference_mode()
def audit(model, original_rows, mode, *, greedy=None, batch_size=64):
    """Greedily decode from original prompts. All rates use the original problem as their unit.

    correct and answer_only_correct both score the exact canonical final number including EOS.
    For traced problems, score the suffix after the last '=' (or the whole output if absent);
    for direct problems, require that the entire output is the number plus EOS.
    structured_answer_correct additionally requires that the generated trace format is valid.
    all_subtotals_correct measures numerical four-term sums; target_prefix_correct instead scores
    the training format's target slots (all zeros for placeholders). Both ignore the final answer.
    First error keys use one-based slot positions; malformed denotes an unparsable prefix.
    generated_tokens counts up to and including the first EOS for each row.
    """
    if mode not in MODES or batch_size <= 0:
        raise ValueError("invalid mode or batch size")
    buckets = defaultdict(list)
    for row in original_rows:
        buckets[row["n"]].append(row)
    if not buckets:
        raise ValueError("audit requires at least one original problem")
    device = next(model.parameters()).device
    decode = greedy if greedy is not None else greedy_uncached
    was_training = model.training
    model.eval()
    by_n = {}
    started = time.perf_counter()
    try:
        for n, rows in sorted(buckets.items()):
            begin = time.perf_counter()
            limit = generation_limit(n, mode)
            if rows[0]["prompt_len"] + limit > min(CONTEXT, getattr(model, "context", CONTEXT)):
                raise ValueError(f"n={n} prompt plus maximum suffix exceeds context")
            tally, sem, target = Counter(), Counter(), Counter()
            for i in range(0, len(rows), batch_size):
                batch = rows[i:i + batch_size]
                prompts = torch.tensor([r["ids"][:r["prompt_len"]] for r in batch], dtype=torch.long, device=device)
                out = decode(model, prompts, limit, END)
                if out.ndim != 2 or out.shape[0] != len(batch) or not 0 < out.shape[1] <= limit:
                    raise ValueError("greedy decoder must return a B x T tensor of new tokens within the requested limit")
                tally["decoder_token_slots"] += out.numel()
                for row, tokens in zip(batch, out.tolist()):
                    _observe(row, tokens, mode, tally, sem, target)
            by_n[str(n)] = _summarize(n, mode, tally, len(rows), time.perf_counter() - begin, sem, target)
    finally:
        model.train(was_training)
    elapsed = time.perf_counter() - started
    tokens = sum(stats["generated_tokens"] for stats in by_n.values())
    return {"mode": mode, "by_n": by_n, "seconds": elapsed, "generated_tokens": tokens,
            "decoder_token_slots": sum(stats["decoder_token_slots"] for stats in by_n.values()),
            "tokens_per_second": tokens / elapsed if elapsed else None}
