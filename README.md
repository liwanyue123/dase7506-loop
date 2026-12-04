# DASE7506: when looping a transformer helps

Wanyue Li, student ID 3030111401.

The report is [`DASE7506_3030111401_Wanyue Li.pdf`](DASE7506_3030111401_Wanyue%20Li.pdf).
It compares two kinds of looping. An outer loop that repeats a learned one-hop lookup raises eight-hop accuracy from 22/256 to 256/256 on two seeds. Tied layers inside one forward pass do not give a stable gain on addition or WikiText-2. They do reduce the parameter count by 59.3% at a matched depth of twelve block applications.

`python verify_reported.py` checks those logged counts against the files in this repository. It does not need a GPU.

## Environment

The GPU runs used PyTorch 2.7.1 with CUDA 11.8. The pointer reproduction below runs on CPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

WikiText-2 train and validation text, and the course BPE-2048 tokenizer, are in `course_data/`. The WikiText-2 test split is not included and was not used for training or checkpoint selection.

## Reproduce the eight-hop result

This retrains the 5,168-parameter reader. On the machine used for the paper it finishes in a few minutes on one CPU thread.

```bash
python train_pointer_memory.py \
  --name repro-soft-s1 \
  --state-feedback soft \
  --seed 1 \
  --device cpu
```

The released seed-1 checkpoint is `runs/r3-hop-memory-soft-s1/best.pt`. Its `done.json` records 256/256 at eight hops and 21/256 when only the first read is used, on the frozen validation split, and 256/256 against 22/256 on the fresh draw from seed 482901. A rerun of the command above, on 4 December 2026, reproduced those four counts in under two seconds. The model has 5,168 parameters, so that runtime is expected on CPU. Seed 2 is `runs/r3-hop-memory-soft-s2`. The hidden-state controls are the `r3-hop-memory-hidden-s*` runs. The same command with `--state-feedback hidden` is the negative control.

## Other recorded comparisons

Pointer, one forward pass versus an outer loop, one seed:

```bash
python train_pointer_direct.py --name direct-L1 --loops 1 --seed 1
python train_pointer_slots.py --name factor-L1 --loops 1 --edge-encoding factor --edge-curriculum --seed 1
```

The released logs are `runs/r3-hop-direct-k2-L{1,4}` and `runs/r3-hop-factor-k2-L{1,4}-curr`. Slot and direct training expect a CUDA device, as in `train_wt.py`.

WikiText-2, 4,000 steps, batch 64, width 128. Validation bits per byte only:

```bash
python train_wt.py --name wt-k4-L3 --layers 4 --loops 3 --seed 1
python train_wt.py --name wt-k12-L1 --layers 12 --loops 1 --seed 1
```

Released checkpoints: `runs/r2-wt-k4-L3`, `runs/r2-wt-k12-L1`, and the fixed-depth seeds `runs/r3-wt-k4-fixed-s2` and `runs/r3-wt-k4-fixed-s3`. Seed 1 of that fixed schedule is `r2-wt-k4-L3`.

Addition, the paired direct run:

```bash
python train_add.py --name add-k2-L1 --layers 2 --loops 1 --steps 80000 \
  --seed 1 --scratch-mode direct --random-position-offset --exclude-eval-pairs
python train_add.py --name add-k2-L6 --layers 2 --loops 6 --steps 80000 \
  --seed 1 --scratch-mode direct --random-position-offset --exclude-eval-pairs
```

Check the flags in `train_add.py` if a flag name differs: the released jobs used 80,000 steps, batch 128, width 128, four heads, learning rate 0.001, and position offsets from 0 to 18. Logs and weights are `runs/r6-add-k2-L{1,6}-direct-s1`. The greedy audit of `final.pt` is `results/addition_final_greedy_audit.json`.

The Qwen2.5-0.5B control is optional. It needs the public base model `Qwen/Qwen2.5-0.5B` at revision `060db6499f32faf8b98477b0a26969ef7d8b9987` and a GPU. The training code is `qwen_control/train_control.py`. The two-seed log is `results/two_seed_comparison.json`. Base weights are not in this repository.

## Layout

| Path | Contents |
|---|---|
| `model.py` | Pre-norm transformer with `k` layers applied `L` times |
| `train_pointer_memory.py` | Outer-loop pointer reader |
| `train_pointer_slots.py`, `train_pointer_direct.py` | Factorized reader and single-pass control |
| `train_wt.py`, `train_add.py` | WikiText-2 and addition |
| `induction_splits_v3/` | Frozen pointer splits, 256 per hop |
| `addition_splits/` | Frozen addition splits |
| `runs/` | Checkpoints and `done.json` for the runs cited in the report |
| `paper/main.tex` | Report source |

`python verify_reported.py` is the check that the report tables match these logs.
