"""Exercise arithmetic training layer routing on tiny, fully native Qwen2 checkpoints."""
import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
import transformers
from transformers import Qwen2Config, Qwen2ForCausalLM
from train_control import configure_layers, load_weights, save_weights


def run(device):
    torch.manual_seed(817031)
    torch.set_num_threads(1)
    cfg = Qwen2Config(vocab_size=96, hidden_size=32, intermediate_size=64,
                      num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=24,
                      max_position_embeddings=128, tie_word_embeddings=True, use_cache=False,
                      attention_dropout=0.0)
    cfg._attn_implementation = "sdpa"
    baseline = Qwen2ForCausalLM(cfg).to(device).eval()
    baseline.tie_weights()
    ids = torch.tensor([[4, 2, 9, 12, 10, 7, 1], [8, 3, 6, 1, 10, 9, 5]], device=device)

    def forward(model, tokens):
        return model(input_ids=tokens, use_cache=False, return_dict=True).logits

    def checked_forward(loops, mode):
        model = copy.deepcopy(baseline)
        original = list(model.model.layers)
        indices = configure_layers(model, loops, mode)
        expected = list(range(11)) + [11, 12] * loops + list(range(13, 24))
        assert indices == expected
        layers = model.model.layers
        assert len(layers) == model.config.num_hidden_layers == len(expected)
        assert model.lm_head.weight is model.model.embed_tokens.weight
        observed = []
        handles = [layer.register_forward_hook(
            lambda layer, args, result: observed.append(layer.self_attn.layer_idx)) for layer in layers]
        with torch.no_grad():
            output = forward(model, ids)
        for handle in handles:
            handle.remove()
        assert observed == list(range(len(expected))), observed
        assert [indices[call] for call in observed].count(11) == loops
        assert [indices[call] for call in observed].count(12) == loops
        assert layers[-1] is original[23]
        for index, src in enumerate(indices):
            for name, param in original[src].named_parameters():
                routed = layers[index].get_parameter(name)
                if mode == "shared" or index == indices.index(src):
                    assert param is routed, (index, src, name)
                else:
                    assert param is not routed and param.data_ptr() != routed.data_ptr()
                    assert torch.equal(param, routed)
        suffix = ids.clone()
        suffix[:, -2:] = (suffix[:, -2:] + 3) % cfg.vocab_size
        with torch.no_grad():
            changed = forward(model, suffix)
        torch.testing.assert_close(output[:, :-2], changed[:, :-2], rtol=1e-5, atol=2e-6)
        assert not torch.equal(output[:, -1], changed[:, -1])
        return model, output

    with torch.no_grad():
        native = forward(baseline, ids)
    summary = {}
    for loops in (1, 2, 4):
        shared, shared_logits = checked_forward(loops, "shared")
        dense, dense_logits = checked_forward(loops, "dense")
        torch.testing.assert_close(shared_logits, dense_logits, rtol=0, atol=0)
        if loops == 1:
            torch.testing.assert_close(shared_logits, native, rtol=0, atol=0)
        summary[loops] = dict(applied_layers=len(shared.model.layers),
                              parameters_shared=sum(p.numel() for p in shared.parameters()),
                              parameters_dense=sum(p.numel() for p in dense.parameters()))
    assert summary[1]["parameters_shared"] == summary[4]["parameters_shared"]
    assert summary[4]["parameters_dense"] > summary[2]["parameters_dense"] > summary[1]["parameters_dense"]

    def loss(model):
        pred = forward(model, ids)
        return F.cross_entropy(pred[:, :-1].flatten(0, 1), ids[:, 1:].flatten())

    loss(shared).backward()
    loss(dense).backward()
    max_gradient_diff = 0.0
    for start in (11, 12):
        for name, param in shared.model.layers[start].named_parameters():
            grads = [dense.model.layers[start+2*k].get_parameter(name).grad for k in range(4)]
            dense_sum = torch.stack(grads).sum(0)
            max_gradient_diff = max(max_gradient_diff, (param.grad-dense_sum).abs().max().item())
            torch.testing.assert_close(param.grad, dense_sum, rtol=1e-4, atol=2e-6)
    for model in (dense, shared):
        torch.optim.SGD(model.parameters(), lr=0.1).step()
    name = "mlp.down_proj.weight"
    assert shared.model.layers[11].get_parameter(name) is shared.model.layers[13].get_parameter(name)
    assert not torch.equal(dense.model.layers[11].get_parameter(name), dense.model.layers[13].get_parameter(name))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "checkpoint.pt"
        save_weights(shared, path)
        restored = copy.deepcopy(baseline)
        configure_layers(restored, 4, "shared")
        load_weights(restored, path)
        for (name, p), (other, q) in zip(restored.named_parameters(), shared.named_parameters(), strict=True):
            assert name == other and torch.equal(p, q.to(torch.bfloat16).float())
        assert restored.model.layers[11].get_parameter("mlp.down_proj.weight") is restored.model.layers[17].get_parameter("mlp.down_proj.weight")
    return dict(device=device, torch=torch.__version__, transformers=transformers.__version__,
                by_loop=summary, max_abs_tied_vs_summed_gradient_error=max_gradient_diff,
                checkpoint_bfloat16_roundtrip=True, checks="passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    print(json.dumps(run(parser.parse_args().device), indent=2))
