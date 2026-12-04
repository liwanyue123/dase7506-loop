"""p-hop pointer following on a permutation.

Sixteen symbols form a random permutation. Every symbol has one outgoing
edge, so degree does not reveal the answer. The query gives a start symbol
and a hop count in {1, 2, 4, 8}. The target is the symbol reached by
following that many edges, plus an end marker.
"""
from collections import defaultdict
from hashlib import sha256
import json
import random
from pathlib import Path

import torch

NODES = list("abcdefghijklmnop")
HOP_CHAR = {1: "1", 2: "2", 4: "4", 8: "8"}
SEP = "|"
EQ = "="
END_CH = "$"
CHARS = "".join(NODES) + "1248" + SEP + EQ + END_CH
PAD = len(CHARS)
VOCAB = PAD + 1
STOI = {char: index for index, char in enumerate(CHARS)}
END = STOI[END_CH]
HOPS = (1, 2, 4, 8)
CONTEXT = 64
ROOT = Path(__file__).resolve().parent
SPLIT_DIRS = {version: ROOT / f"induction_splits_{version}" for version in ("v2", "v3")}


def encode(text):
    return [STOI[char] for char in text]


def make_example(rng, hops, dataset_version="v3"):
    if dataset_version not in SPLIT_DIRS:
        raise ValueError(f"unsupported induction dataset {dataset_version!r}; available versions: v2, v3")
    for _ in range(1000):
        images = rng.sample(NODES, len(NODES))
        edges = list(zip(NODES, images))
        successor = dict(edges)
        start = rng.choice(NODES)
        node = start
        for _ in range(hops):
            node = successor[node]
        if dataset_version == "v2" or node != start:
            break
    else:
        raise RuntimeError(f"could not sample a {hops}-hop that leaves the start")
    rng.shuffle(edges)
    shown = "".join(source + target + SEP for source, target in edges)
    prompt = shown + EQ + start + HOP_CHAR[hops]
    answer = node + END_CH
    text = prompt + answer
    ids = encode(text)
    if len(ids) > CONTEXT:
        raise RuntimeError(f"example length {len(ids)} exceeds context {CONTEXT}")
    return {"hops": hops, "ids": ids, "prompt_len": len(prompt), "text": text}


def generate_split(path, count_per_hop, seed, dataset_version="v3"):
    rng = random.Random(seed)
    rows = []
    for hops in HOPS:
        for _ in range(count_per_hop):
            example = make_example(rng, hops, dataset_version)
            rows.append({"hops": example["hops"], "text": example["text"], "prompt_len": example["prompt_len"]})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def ensure_splits(dataset_version="v3"):
    split_dir = SPLIT_DIRS[dataset_version]
    paths = {}
    for name, seed in (("validation", 3000), ("test", 4000)):
        path = split_dir / f"{name}.jsonl"
        if not path.exists():
            generate_split(path, 256, seed, dataset_version)
        paths[name] = path
    return paths


def load_split_with_hash(name, dataset_version="v3"):
    path = ensure_splits(dataset_version)[name]
    raw = path.read_bytes()
    rows = []
    for line in raw.splitlines():
        row = json.loads(line)
        row["ids"] = encode(row["text"])
        rows.append(row)
    return rows, sha256(raw).hexdigest()


def load_split(name, dataset_version="v3"):
    return load_split_with_hash(name, dataset_version)[0]


def collate(examples):
    length = max(len(example["ids"]) for example in examples)
    inputs = torch.full((len(examples), length), PAD, dtype=torch.long)
    prompt_lens = torch.empty(len(examples), dtype=torch.long)
    for row, example in enumerate(examples):
        ids = example["ids"]
        inputs[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        prompt_lens[row] = example["prompt_len"]
    return inputs, prompt_lens


def loss_targets(inputs, prompt_lens):
    targets = inputs[:, 1:].clone()
    positions = torch.arange(targets.shape[1], device=inputs.device).unsqueeze(0)
    targets = targets.masked_fill(positions < (prompt_lens.unsqueeze(1) - 1), -100)
    targets = targets.masked_fill(inputs[:, 1:] == PAD, -100)
    return targets


def _mean_by_hop(counts, totals):
    result = {str(h): counts[h] / totals[h] for h in HOPS if totals[h]}
    result["mean"] = sum(result.values()) / len(result)
    return result


def graph_intervention(rows, predictions):
    """Reuse observed predictions from other graphs with identical start and hop.

    For each source, try cyclically ordered partners with changed answers first.
    Partners can be reused. Counts use the original prompt as the unit.
    """
    groups = defaultdict(list)
    graphs = []
    answers = []
    for i, row in enumerate(rows):
        graph, query = row["text"][:row["prompt_len"]].split(EQ)
        groups[query].append(i)
        graphs.append(tuple(sorted(graph.rstrip(SEP).split(SEP))))
        answers.append(row["ids"][row["prompt_len"]])

    totals = {h: defaultdict(int) for h in HOPS}
    for group in groups.values():
        for pos, i in enumerate(group):
            counts = totals[rows[i]["hops"]]
            counts["source_count"] += 1
            candidates = [j for j in group[pos + 1:] + group[:pos] if graphs[i] != graphs[j]]
            if not candidates:
                continue
            j = next((j for j in candidates if answers[j] != answers[i]), candidates[0])
            counts["pair_count"] += 1
            changed = predictions[i] != predictions[j]
            counts["prediction_changed_count"] += int(changed)
            if answers[i] != answers[j]:
                counts["changed_gold_count"] += 1
                original_correct = predictions[i] == answers[i]
                counts["original_correct_changed_gold_count"] += int(original_correct)
                counts["changed_to_new_gold_count"] += int(changed and predictions[j] == answers[j])
                counts["both_correct_changed_gold_count"] += int(original_correct and predictions[j] == answers[j])

    def summarize(c):
        keys = ("source_count", "pair_count", "prediction_changed_count", "changed_gold_count",
                "original_correct_changed_gold_count", "changed_to_new_gold_count", "both_correct_changed_gold_count")
        result = {key: c.get(key, 0) for key in keys}
        for key, numerator, denominator in (
            ("prediction_change_rate", "prediction_changed_count", "pair_count"),
            ("changed_to_new_gold_rate", "changed_to_new_gold_count", "changed_gold_count"),
            ("both_correct_rate", "both_correct_changed_gold_count", "changed_gold_count"),
            ("correct_switch_given_original_correct", "both_correct_changed_gold_count", "original_correct_changed_gold_count"),
        ):
            result[key] = result[numerator] / result[denominator] if result[denominator] else None
        return result

    overall = defaultdict(int)
    for counts in totals.values():
        for key, value in counts.items():
            overall[key] += value
    return {"overall": summarize(overall), "by_hop": {str(h): summarize(totals[h]) for h in HOPS}}


@torch.no_grad()
def accuracy_by_hop(model, rows, include_intervention=False):
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    totals = defaultdict(int)
    exact = defaultdict(int)
    answer = defaultdict(int)
    end = defaultdict(int)
    predictions = []
    try:
        for start in range(0, len(rows), 64):
            batch = rows[start:start + 64]
            prompts = torch.tensor(
                [row["ids"][:row["prompt_len"]] for row in batch], dtype=torch.long, device=device
            )
            first = model(prompts)[:, -1].argmax(-1)
            second = model(torch.cat((prompts, first[:, None]), dim=1))[:, -1].argmax(-1)
            first_ids = first.tolist()
            predictions.extend(first_ids)
            for row, first_id, second_id in zip(batch, first_ids, second.tolist()):
                h = row["hops"]
                totals[h] += 1
                right_answer = first_id == row["ids"][row["prompt_len"]]
                right_end = second_id == END
                answer[h] += right_answer
                end[h] += right_end
                exact[h] += right_answer and right_end
    finally:
        model.train(was_training)
    score = _mean_by_hop(exact, totals)
    score["answer_accuracy"] = _mean_by_hop(answer, totals)
    score["end_accuracy"] = _mean_by_hop(end, totals)
    if include_intervention:
        score["graph_intervention"] = graph_intervention(rows, predictions)
    return score
