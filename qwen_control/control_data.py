"""Synthetic addition samples and unrestricted, autoregressive Qwen scoring."""
import hashlib
import importlib.util
import json
import random
import re
import statistics
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch


TRAIN_LENGTHS = (2, 4, 8, 16, 32)
EVAL_LENGTHS = (2, 4, 8, 16, 24, 32)
N24_SEED = {"test": 240173, "validation": 240172}


class ArithmeticData:
    def __init__(self, project, tokenizer, seed):
        self.project = Path(project).resolve()
        spec = importlib.util.spec_from_file_location("loop_project_addition", self.project / "addition.py")
        addition = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(addition)
        self.make_example = addition.make_example
        if tuple(addition.NS) != TRAIN_LENGTHS:
            raise ValueError(f"Unexpected training lengths {addition.NS}")
        self.rng = random.Random(seed)
        self.samples_seen = 0
        self._digest = hashlib.sha256()
        self.train_counts = Counter()
        self.tokenizer = tokenizer
        self.eos = tokenizer.eos_token_id
        if not isinstance(self.eos, int):
            raise ValueError("The tokenizer must define one native EOS.")
        self.pad = self.eos if tokenizer.pad_token_id is None else tokenizer.pad_token_id
        self.ids = {}
        for char in "0123456789+=":
            token = tokenizer.encode(char, add_special_tokens=False)
            if len(token) != 1 or tokenizer.decode(token) != char:
                raise ValueError(f"Expected a single native token for {char!r}")
            self.ids[char] = token[0]
        probe = "012+345+678+909=2034"
        if tokenizer.encode(probe, add_special_tokens=False) != [self.ids[ch] for ch in probe]:
            raise ValueError("Tokenizer merges arithmetic characters in context")
        self.by_split = {}
        self.split_digests = {}
        self.excluded = set()
        for split in ("validation", "test"):
            payload = (self.project / "addition_splits" / f"{split}.jsonl").read_bytes()
            groups = {n: [] for n in TRAIN_LENGTHS}
            self.split_digests[split] = hashlib.sha256(payload).hexdigest()
            for line in payload.splitlines():
                row = json.loads(line)
                prompt, gold = self._split(row)
                groups[row["n"]].append((prompt, gold))
                if row["n"] == 2:
                    self.excluded.add(tuple(sorted(map(int, prompt[:-1].split("+")))))
            n24_rng = random.Random(N24_SEED[split])
            groups[24] = [self._split(self.make_example(n24_rng, 24)) for _ in range(256)]
            self.split_digests[split + "_n24"] = hashlib.sha256(
                "".join(p + g + "$\n" for p, g in groups[24]).encode()
            ).hexdigest()
            self.by_split[split] = groups

    @staticmethod
    def _split(row):
        text = row["text"]
        prompt, gold = text[:row["prompt_len"]], text[row["prompt_len"]:-1]
        if text[-1] != "$" or not prompt.endswith("=") or len(prompt) != 4 * row["n"]:
            raise ValueError(f"Unexpected addition row {text!r}")
        if str(sum(map(int, prompt[:-1].split("+")))) != gold:
            raise ValueError(f"Incorrect reference for {text!r}")
        return prompt, gold

    def train_digest(self):
        return self._digest.hexdigest()

    def train_batch(self, batch_size, device):
        sequences, starts = [], []
        for _ in range(batch_size):
            n = self.rng.choice(TRAIN_LENGTHS)
            example = self.make_example(self.rng, n, self.excluded)
            text = example["text"]
            self._digest.update((text + "\n").encode())
            self.train_counts[n] += 1
            sequences.append([self.ids[c] for c in text[:-1]] + [self.eos])
            starts.append(example["prompt_len"])
        self.samples_seen += batch_size
        width = max(map(len, sequences))
        inputs = torch.tensor([s + [self.pad] * (width - len(s)) for s in sequences], dtype=torch.long)
        positions = torch.arange(width)
        attention = positions < torch.tensor(list(map(len, sequences))).unsqueeze(1)
        answers = positions >= torch.tensor(starts).unsqueeze(1)
        labels = inputs.masked_fill(~(attention & answers), -100)
        return inputs.to(device), attention.to(device), labels.to(device)

    @torch.inference_mode()
    def evaluate(self, model, split="test", n_per_length=256, batch_size=16, device="cuda",
                 out=None, lengths=EVAL_LENGTHS):
        if split not in self.by_split or n_per_length < 1 or batch_size < 1:
            raise ValueError("Invalid split or number of examples")
        if not lengths or len(set(lengths)) != len(lengths):
            raise ValueError("Expected distinct evaluation lengths")
        was_training = model.training
        model.eval()
        output = Path(out) if out is not None else None
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        by_n = {}
        device = torch.device(device)
        dtype = next(model.parameters()).dtype
        if dtype == torch.float32:
            dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
        autocast = torch.autocast(device.type, dtype=dtype) if device.type == "cuda" else nullcontext()
        try:
            with autocast:
                for n in lengths:
                    group = self.by_split[split][n]
                    if len(group) < n_per_length:
                        raise ValueError(f"Only {len(group)} rows available for {split}, n={n}")
                    group_rows = []
                    for start in range(0, n_per_length, batch_size):
                        batch = group[start:min(start + batch_size, n_per_length)]
                        prompts = torch.tensor([[self.ids[c] for c in p] for p, _ in batch],
                                               dtype=torch.long, device=device)
                        ids = prompts
                        done = torch.zeros(len(batch), dtype=torch.bool, device=device)
                        predictions = []
                        for _ in range(6):
                            # Per-length batches have no padding; each last state is a real token.
                            hidden = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
                            nxt = model.lm_head(hidden[:, -1]).argmax(dim=-1)
                            nxt = nxt.masked_fill(done, self.eos)
                            predictions.append(nxt)
                            done = done | nxt.eq(self.eos)
                            if bool(done.all()):
                                break
                            ids = torch.cat((ids, nxt.unsqueeze(1)), dim=1)
                        for j, (tokens, (prompt, gold)) in enumerate(zip(torch.stack(predictions, 1).tolist(), batch)):
                            ended = self.eos in tokens
                            if ended:
                                tokens = tokens[:tokens.index(self.eos)]
                            raw = self.tokenizer.decode(tokens, skip_special_tokens=False,
                                                        clean_up_tokenization_spaces=False)
                            valid = ended and re.fullmatch(r"0|[1-9][0-9]*", raw) is not None
                            exact = ended and tokens == [self.ids[c] for c in gold]
                            group_rows.append(dict(n=n, index=start + j, expression=prompt, gold=gold,
                                                   raw=raw, ended=ended, format_valid=valid, correct=exact,
                                                   absolute_error=abs(int(raw) - int(gold)) if valid else None))
                    correct = sum(r["correct"] for r in group_rows)
                    valid = sum(r["format_valid"] for r in group_rows)
                    errors = [r["absolute_error"] for r in group_rows if r["format_valid"]]
                    by_n[str(n)] = dict(total=len(group_rows), correct=correct, accuracy=correct / len(group_rows),
                                        format_valid=valid, wrong_numeric=valid-correct,
                                        truncated=sum(not r["ended"] for r in group_rows),
                                        median_absolute_error_valid=statistics.median(errors) if errors else None)
                    rows.extend(group_rows)
        finally:
            model.train(was_training)
        if output is not None:
            tmp = output.with_suffix(output.suffix + ".pending")
            with tmp.open("w") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=True) + "\n")
            tmp.replace(output)
        return dict(split=split, by_n=by_n, total=len(rows), correct=sum(r["correct"] for r in rows),
                    split_sha256=self.split_digests[split], n24_sha256=self.split_digests[split + "_n24"],
                    n24_seed=N24_SEED[split], greedy=True, max_new_tokens=6, eos_token_id=self.eos)
