# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Convert NeMo RL sharded safetensors checkpoints to HuggingFace format.

Uses nemo_automodel's consolidation utility which correctly handles
FSDP2 + TP sharded safetensors with DCP metadata.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

_AUTOMODEL_ROOT = os.path.join(
    os.path.dirname(__file__), os.pardir,
    "3rdparty", "Automodel-workspace", "Automodel",
)
if os.path.isdir(_AUTOMODEL_ROOT) and _AUTOMODEL_ROOT not in sys.path:
    sys.path.insert(0, _AUTOMODEL_ROOT)

from nemo_automodel.components.checkpoint._backports.consolidate_hf_safetensors import (  # noqa: E402
    consolidate_safetensors_files,
)


def merge_sharded_checkpoint(model_dir: str, output_dir: str, model_name: str) -> None:
    """Consolidate FSDP2+TP sharded safetensors into a single HuggingFace checkpoint.

    Args:
        model_dir: Path containing shard-XXXXX-model-*.safetensors files
        output_dir: Path to write the merged HF checkpoint
        model_name: HuggingFace model name for config and tokenizer
    """
    shard_files = sorted(glob.glob(os.path.join(model_dir, "shard-*-model-*.safetensors")))
    if not shard_files:
        raise FileNotFoundError(f"No shard files found in {model_dir}")
    print(f"  Found {len(shard_files)} shard files")

    hf_metadata_dir = os.path.join(model_dir, ".hf_metadata")
    mapping_path = os.path.join(hf_metadata_dir, "fqn_to_file_index_mapping.json")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"Missing {mapping_path} — cannot consolidate without FQN mapping")

    with open(mapping_path) as f:
        fqn_to_index_mapping: dict[str, int] = json.load(f)

    print(f"  Consolidating {len(fqn_to_index_mapping)} parameters ...")
    os.makedirs(output_dir, exist_ok=True)
    consolidate_safetensors_files(
        input_dir=model_dir,
        output_dir=output_dir,
        fqn_to_index_mapping=fqn_to_index_mapping,
        num_threads=4,
    )

    # Copy config / generation_config from .hf_metadata
    for fname in ("config.json", "generation_config.json"):
        src = os.path.join(hf_metadata_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_dir, fname))

    # Save tokenizer
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        tokenizer.save_pretrained(output_dir)
    except Exception as e:
        print(f"  Warning: could not save tokenizer: {e}")


def find_checkpoint_steps(ckpt_dir: str) -> list[int]:
    """Find all available checkpoint steps in the directory."""
    step_dirs = glob.glob(os.path.join(ckpt_dir, "step_*"))
    steps = []
    for d in step_dirs:
        basename = os.path.basename(d)
        if basename.startswith("step_"):
            try:
                steps.append(int(basename.split("_")[1]))
            except ValueError:
                continue
    return sorted(steps)


def parse_args():
    parser = argparse.ArgumentParser(description="Convert sharded checkpoints to HuggingFace format")
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        required=True,
        help="Base checkpoint directory containing step_* subdirectories",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="HuggingFace model name for config/tokenizer (e.g. Qwen/Qwen3-0.6B)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        nargs="*",
        default=None,
        help="Specific steps to convert. If not provided, converts all available steps.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing HF checkpoints",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    steps = sorted(args.steps) if args.steps is not None else find_checkpoint_steps(args.ckpt_dir)

    if not steps:
        print(f"No checkpoint steps found in {args.ckpt_dir}")
        return

    print(f"Found {len(steps)} checkpoint steps: {steps}")
    print(f"Model: {args.model_name}")
    print(f"Overwrite: {args.overwrite}")
    print()

    for step in steps:
        model_dir = os.path.join(args.ckpt_dir, f"step_{step}", "policy", "weights", "model")
        hf_path = os.path.join(args.ckpt_dir, f"step_{step}", "hf_model")

        if not os.path.exists(model_dir):
            print(f"[SKIP] step_{step}: model dir not found at {model_dir}")
            continue

        if (
            os.path.exists(os.path.join(hf_path, "model.safetensors.index.json"))
            and os.path.exists(os.path.join(hf_path, "config.json"))
            and not args.overwrite
        ):
            print(f"[SKIP] step_{step}: HF checkpoint already exists at {hf_path}")
            continue

        print(f"[CONVERT] step_{step}")
        try:
            merge_sharded_checkpoint(model_dir, hf_path, args.model_name)
            print(f"  -> Saved to {hf_path}")
        except Exception as e:
            print(f"  -> FAILED: {e}")
            import traceback

            traceback.print_exc()

    print("\nAll conversions complete.")


if __name__ == "__main__":
    main()
