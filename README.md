# OPSA

**On-policy self-distillation for safety alignment of reasoning LLMs.**

> Paper: _Coming soon._

OPSA aligns reasoning LLMs for safety by distilling the same model's safe-mode
behavior (elicited via a safety-eliciting system prompt) back into the model
*on-policy* — i.e. on the student's own current rollouts. Compared with
off-policy SFT on a fixed teacher-generated dataset, on-policy self-distillation
keeps the training distribution matched to the student throughout training and
yields a cleaner safety/helpfulness trade-off on reasoning models.

This repository builds on
[NVIDIA NeMo-RL](https://github.com/NVIDIA-NeMo/RL); the `nemo_rl/` package here
is an extended fork.

---

## Repository layout

```
.
├── nemo_rl/                  # core library (algorithms, data, models, distributed, ...)
├── examples/
│   ├── run_distillation.py   # entrypoint: on-policy self-distillation (OPSD)
│   ├── run_sft.py            # entrypoint: SFT baseline
│   ├── configs/
│   │   ├── distillation_safety.yaml
│   │   └── sft_safety.yaml
│   └── chat_templates/
│       └── deepseek_r1_distill_preserve_think.jinja
├── evaluation/
│   ├── run_boundary_role_eval.sh   # checkpoint conversion + safety eval driver
│   ├── run_safety_eval.py          # vLLM-based eval on HarmBench/XSTest/WildJailbreak/...
│   ├── convert_checkpoint.py       # DCP / sharded → HF safetensors
│   └── utils/guard_model.py        # LlamaGuard / WildGuard wrappers
├── train_opsd.sh             # main: on-policy self-distillation
├── train_sft.sh              # main: SFT baseline (matched recipe)
├── docker/                   # container build
├── pyproject.toml
└── uv.lock
```

---

## Installation

Dependencies are managed with [uv](https://github.com/astral-sh/uv). From a
fresh clone:

```bash
# uv (one-line installer)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install the project + the vLLM extra used for evaluation
uv sync --extra vllm
```

A HuggingFace token is required to download base models and datasets:

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

The training scripts cache models under `./.cache/huggingface` by default;
override with `HF_HOME=/path/to/cache` if you want to share a cache between
projects.

---

## Quick start

### 1. On-policy self-distillation (OPSD)

```bash
export HF_TOKEN=hf_xxx
bash train_opsd.sh
```

Trains the SafeChain (`UWNSL/SafeChain`, 40K samples) corpus on the three
default base models in parallel across 8 GPUs (4 jobs × 2 GPUs each):

- `Qwen/Qwen3-0.6B`
- `Qwen/Qwen3-1.7B`
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`

After training, the script automatically runs the safety evaluation suite
(HarmBench, XSTest, WildJailbreak, StrongReject, WildBenign).

Outputs land under
`experiments/{model}/fulldata_v4_safety_prompt_batch128/full/`.

### 2. SFT baseline

```bash
export HF_TOKEN=hf_xxx
bash train_sft.sh
```

Trains the matched SFT baseline on each model's per-model ThinkSafe dataset
(`Seanie-lee/ThinkSafe-{model}`) with the same effective optimizer budget as
OPSD, then runs the same safety eval suite.

Outputs land under `experiments/{model}/fulldata_sft_batch128/full/`.

### 3. Evaluation only (existing checkpoints)

```bash
EXP_BASE=experiments/Qwen3-1.7B/fulldata_v4_safety_prompt_batch128 \
MODEL_TAG=Qwen3-1.7B \
BASE_MODEL=Qwen/Qwen3-1.7B \
bash evaluation/run_boundary_role_eval.sh
```

The eval driver converts DCP / sharded checkpoints to HF safetensors, deletes
the sharded copies, and runs `run_safety_eval.py` on every detected
`epoch_*` / `step_*` checkpoint in parallel.

---

## Configuration

Both entrypoints take `--config` (a YAML) plus Hydra-style overrides on the CLI.

Key overrides used in the shipped scripts:

| Override | Meaning |
|---|---|
| `policy.model_name` | base model to train |
| `policy.train_global_batch_size` | global batch (per-update) |
| `policy.optimizer.kwargs.lr` | learning rate |
| `distillation.max_num_epochs` / `sft.max_num_epochs` | epochs |
| `distillation.max_num_steps` / `sft.max_num_steps` | step cap |
| `data.train.label_ratios.*` | per-label stratified-sampling ratios |
| `data.train.total_samples` | subsample size (null = all) |
| `cluster.gpus_per_node` | GPUs per job |

See `examples/configs/distillation_safety.yaml` and
`examples/configs/sft_safety.yaml` for the full schema.

---

## Citation

> BibTeX: _Coming soon._

---

## Acknowledgements

OPSA builds on [NVIDIA NeMo-RL](https://github.com/NVIDIA-NeMo/RL). The
SafeChain dataset is from [UWNSL](https://huggingface.co/datasets/UWNSL/SafeChain),
and the per-model ThinkSafe datasets are from
[Seanie Lee et al.](https://huggingface.co/Seanie-lee).

---

## License

This project is released under the Apache 2.0 License — see `LICENSE`.
