"""Controlled full-parameter arithmetic adaptation of the Qwen2.5-0.5B base model."""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def configure_layers(model, loops, mode, start=11):
    """Keep the original stack, replaying its central pair with tied or independent weights."""
    original = list(model.model.layers)
    if mode not in {"shared", "dense"} or loops < 1 or not 0 <= start < len(original) - 1:
        raise ValueError("Invalid repeated layer selection")
    cfg = model.config
    if getattr(cfg, "use_sliding_window", False):
        raise ValueError("This comparison expects full attention at every original layer")
    schedule = list(range(start)) + list(range(start, start + 2)) * loops + list(range(start + 2, len(original)))
    seen = set()
    expanded = []
    for index, source in enumerate(schedule):
        layer = original[source]
        if source in seen:
            # Each application has its own attention layer index. Shared copies alias
            # the exact Parameter objects, so .parameters() and AdamW see each only once.
            memo = {id(param): param for param in layer.parameters()} if mode == "shared" else {}
            # Preserve one common config even when deep-copying a decoder layer.
            memo[id(cfg)] = cfg
            layer = copy.deepcopy(layer, memo)
        seen.add(source)
        layer.self_attn.layer_idx = index
        expanded.append(layer)
    if hasattr(cfg, "layer_types") and cfg.layer_types is not None:
        types = list(cfg.layer_types)
        if any(kind != "full_attention" for kind in types):
            raise ValueError("Expected all full-attention layers")
        cfg.layer_types = [types[source] for source in schedule]
    model.model.layers = torch.nn.ModuleList(expanded)
    cfg.num_hidden_layers = len(expanded)
    cfg.use_cache = False
    return schedule


def initial_digest(model):
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        digest.update(name.encode())
        digest.update(str(tuple(param.shape)).encode())
        digest.update(param.detach().reshape(-1)[:16].float().cpu().numpy().tobytes())
    return digest.hexdigest()


def build_model(path, initialization, seed):
    torch.manual_seed(seed)
    if initialization == "pretrained":
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, attn_implementation="sdpa",
                                                   local_files_only=True, trust_remote_code=False)
    else:
        config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32, attn_implementation="sdpa")
    if model.config.model_type != "qwen2" or len(model.model.layers) != 24:
        raise ValueError("Expected Qwen2.5-0.5B Base with 24 original decoder layers")
    return model


def response_loss(model, batch):
    input_ids, mask, labels = batch
    active = labels[:, 1:] != -100
    hidden = model.model(input_ids=input_ids, attention_mask=mask, use_cache=False,
                         return_dict=True).last_hidden_state
    logits = model.lm_head(hidden[:, :-1][active])
    return F.cross_entropy(logits.float(), labels[:, 1:][active], reduction="sum")


def atomic_json(path, result):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def save_weights(model, path):
    # named_parameters omits aliases, including Qwen's tied input/output embedding.
    weights = {name: param.detach().to(device="cpu", dtype=torch.bfloat16)
               for name, param in model.named_parameters()}
    temporary = path.with_suffix(".partial")
    torch.save(weights, temporary)
    os.replace(temporary, path)


def load_weights(model, path):
    values = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    parameters = dict(model.named_parameters())
    if values.keys() != parameters.keys():
        raise ValueError("Saved parameters do not match the requested layer routing")
    with torch.no_grad():
        for name, p in parameters.items():
            if p.shape != values[name].shape:
                raise ValueError(f"Shape mismatch at {name}")
            p.copy_(values[name])


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", choices=("pretrained", "random"), required=True)
    ap.add_argument("--loops", type=int, choices=(1, 2, 4), required=True)
    ap.add_argument("--mode", choices=("dense", "shared"), required=True)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data-seed", type=int, default=607041)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--eval-count", type=int, default=256)
    ap.add_argument("--initial-eval-count", type=int, default=0)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--lengths", type=int, nargs="+", default=[2, 4, 8, 16, 24, 32])
    ap.add_argument("--sweep-loops", type=int, nargs="+", choices=(1, 2, 4), default=[])
    ap.add_argument("--save-weights", action="store_true")
    ap.add_argument("--gradient-checkpointing", action="store_true",
                    help="Recompute decoder blocks during backward with PyTorch non-reentrant checkpointing")
    ap.add_argument("--no-autocast-cache", action="store_true",
                    help="Do not retain BF16 parameter casts across operations within a training forward pass")
    ap.add_argument("--start-weights", type=Path)
    ap.add_argument("--log-every", type=int, default=8)
    args = ap.parse_args()
    if min(args.batch, args.accum, args.eval_batch, args.log_every) < 1 or args.steps < 0:
        ap.error("invalid step, batch, accumulation, evaluation or logging size")
    if args.sweep_loops and args.mode != "shared":
        ap.error("inference sweep requires shared training")
    if not 0 <= args.initial_eval_count <= 256 or not 1 <= args.eval_count <= 256:
        ap.error("initial count must be in [0, 256], final count in [1, 256]")
    return args


def run(args):
    from control_data import ArithmeticData

    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "summary.json").exists():
        raise FileExistsError(args.out / "summary.json")
    random.seed(args.seed)
    use_cuda = args.device == "cuda"
    if use_cuda and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("The CUDA experiment requires BF16 support")
    if use_cuda:
        torch.set_float32_matmul_precision("high")
    model = build_model(args.model, args.init, args.seed)
    base_digest = initial_digest(model)
    # Moving separate aliasing modules across devices may replace Parameter objects.
    # Place the canonical model first, tie its embeddings, then construct repeated applications.
    model.to(args.device)
    model.tie_weights()
    original_layers = list(model.model.layers)
    base_parameter_count = sum(p.numel() for p in model.parameters())
    if base_parameter_count != 494032768 or model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError(f"Unexpected base count or untied vocabulary parameters: {base_parameter_count}")
    original_types = getattr(model.config, "layer_types", None)
    if original_types is not None:
        original_types = list(original_types)
    schedule = configure_layers(model, args.loops, args.mode)
    pair_count = sum(p.numel() for layer in original_layers[11:13] for p in layer.parameters())
    expected_count = base_parameter_count + (args.loops - 1) * pair_count * (args.mode == "dense")
    if sum(p.numel() for p in model.parameters()) != expected_count:
        raise RuntimeError("Unexpected routed parameter count")
    for repeat in range(1, args.loops):
        for offset in range(2):
            first = model.model.layers[11 + offset]
            later = model.model.layers[11 + repeat * 2 + offset]
            if any((a is b) != (args.mode == "shared") for a, b in zip(first.parameters(), later.parameters())):
                raise RuntimeError("Unexpected parameter identity in repeated layers")
    if args.start_weights is not None:
        load_weights(model, args.start_weights)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if not model.is_gradient_checkpointing:
            raise RuntimeError("Model did not enable gradient checkpointing")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    data = ArithmeticData(args.project, tokenizer, args.data_seed)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    meta = dict(config=config, parameters=sum(p.numel() for p in model.parameters()),
                original_layers=24, source_layer_indices=schedule, applied_depth=len(schedule),
                effective_batch=args.batch * args.accum, trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                base_initial_sample_sha256=base_digest, train_dtype="float32", autocast="bfloat16" if use_cuda else None,
                optimizer="AdamW", weight_decay=args.weight_decay, lr_schedule="constant", adam_betas=[0.9, 0.999],
                pytorch=torch.__version__, device_name=torch.cuda.get_device_name() if use_cuda else "cpu")
    atomic_json(args.out / "config.json", meta)

    def evaluate(split, count, filename):
        model.eval()
        with torch.inference_mode(), torch.autocast(args.device, dtype=torch.bfloat16, enabled=use_cuda):
            return data.evaluate(model, split=split, n_per_length=count, batch_size=args.eval_batch,
                                 device=args.device, out=args.out / filename, lengths=tuple(args.lengths))

    initial = evaluate("validation", args.initial_eval_count, "initial_rows.jsonl") if args.initial_eval_count else None
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                                  fused=use_cuda, foreach=False)
    history = []
    start = time.monotonic()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    for step in range(1, args.steps + 1):
        batches = [data.train_batch(args.batch, args.device) for _ in range(args.accum)]
        target_count = sum(int((labels[:, 1:] != -100).sum()) for _, _, labels in batches)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for batch in batches:
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=use_cuda,
                                cache_enabled=not args.no_autocast_cache):
                loss = response_loss(model, batch) / target_count
            loss.backward()
            losses.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        loss_value = float(torch.stack(losses).sum())
        norm_value = float(norm)
        if not math.isfinite(loss_value) or not math.isfinite(norm_value):
            raise FloatingPointError(f"Nonfinite loss or gradient at update {step}")
        optimizer.step()
        stats = dict(step=step, loss=loss_value, grad_norm=norm_value, answer_tokens=target_count)
        history.append(stats)
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(json.dumps(dict(**stats, elapsed=round(time.monotonic()-start, 1))), flush=True)
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    if use_cuda:
        torch.cuda.synchronize()
    train_seconds = time.monotonic()-start
    if args.save_weights:
        save_weights(model, args.out / "final_weights.pt")
    start_eval = time.monotonic()
    final = evaluate("test", args.eval_count, "final_rows.jsonl")
    final_eval_seconds = time.monotonic() - start_eval
    inference_sweep = {}
    for loops in dict.fromkeys(args.sweep_loops):
        if loops == args.loops:
            inference_sweep[str(loops)] = final
            continue
        model.model.layers = torch.nn.ModuleList(original_layers)
        model.config.num_hidden_layers = len(original_layers)
        if original_types is not None:
            model.config.layer_types = list(original_types)
        configure_layers(model, loops, "shared")
        inference_sweep[str(loops)] = evaluate("test", args.eval_count, f"inference_loops_{loops}_rows.jsonl")
    report = dict(**meta, train_seconds=train_seconds, eval_seconds=final_eval_seconds,
                  inference_sweep=inference_sweep, sweep_seconds=time.monotonic()-start_eval-final_eval_seconds,
                  train_history=history, train_stream_sha256=data.train_digest(),
                  samples_seen=data.samples_seen, initial_validation=initial, final_test=final,
                  weights_file="final_weights.pt" if args.save_weights else None,
                  weights_dtype="bfloat16" if args.save_weights else None,
                  peak_memory_bytes=torch.cuda.max_memory_allocated() if use_cuda else None)
    atomic_json(args.out / "summary.json", report)
    print(json.dumps(dict(samples_seen=data.samples_seen, train_seconds=train_seconds, final_test=final)), flush=True)


if __name__ == "__main__":
    run(parse_args())
