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

import random
from typing import Any, Optional

from datasets import Dataset, concatenate_datasets, load_dataset

from nemo_rl.data.datasets.raw_dataset import RawDataset

# Map SafeChain/WildJailbreak labels to Group DRO group ids.
# Group 0 = benign, Group 1 = harmful. Used by Group DRO in the distillation loss
# to automate the harmful↔benign balance (see loss_functions.DistillationLossFn).
LABEL_TO_GROUP: dict[str, int] = {
    "vanilla_benign": 0,
    "adversarial_benign": 0,
    "vanilla_harmful": 1,
    "adversarial_harmful": 1,
}


class SafeChainDataset(RawDataset):
    """Wrapper around the SafeChain dataset (UWNSL/SafeChain) for safety distillation.

    The dataset contains 40K rows with fields: instruction, label, response.
    Labels from WildJailbreak: vanilla_harmful, vanilla_benign, adversarial_harmful, adversarial_benign.

    For on-policy distillation, only the instruction field is used as the user prompt.
    The response is generated on-policy by the student model.

    Args:
        split: Split name for the dataset, default is "train".
        local_dataset_path: Optional path to a local JSON file to load instead of HuggingFace.
            The JSON should contain objects with at least "instruction" and "label" fields.
            When set, label_filter/total_samples/label_ratios/hard_examples_only still apply.
        label_filter: Optional list of labels to keep (e.g., ["vanilla_harmful", "adversarial_harmful"]).
            If None, all labels are included.
        total_samples: Optional total number of samples to use. If None, use all data.
        label_ratios: Optional dict mapping label -> ratio (e.g., {"vanilla_harmful": 0.4, "adversarial_harmful": 0.3,
            "vanilla_benign": 0.1, "adversarial_benign": 0.2}). Ratios are normalized to sum to 1.
            If None, samples are drawn uniformly from all (filtered) data.
        seed: Random seed for reproducible sampling. Default is 42.
        hard_examples_only: If True, only keep prompts that were filtered out by ThinkSafe's safety filtering
            (i.e., prompts where the model generated unsafe responses even with safety prompts). These are
            identified by diffing SafeChain against a ThinkSafe filtered dataset.
        thinksafe_filtered_dataset: HuggingFace dataset ID of the ThinkSafe filtered dataset to diff against.
            Only used when hard_examples_only=True. Default uses LlamaGuard-filtered Qwen3-0.6B.
        add_think_prefix: If True, prepend "<think>\\n" to each response. The UWNSL/SafeChain `response`
            field starts with raw reasoning text and contains a closing `</think>` but no opening
            `<think>` (the dataset card notes this — it was stripped to match the original DeepSeek-R1
            tokenizer template). At inference, R1-Distill / Qwen3 chat templates inject `<think>\\n`
            as part of the generation prompt, so SFT targets must also start with `<think>\\n` to
            avoid a train/inference distribution mismatch. Only affects SFT (distillation reads
            instruction only). Default True.
    """

    def __init__(
        self,
        split: str = "train",
        local_dataset_path: Optional[str] = None,
        label_filter: Optional[list[str]] = None,
        total_samples: Optional[int] = None,
        label_ratios: Optional[dict[str, float]] = None,
        seed: int = 42,
        hard_examples_only: bool = False,
        thinksafe_filtered_dataset: Optional[str] = None,
        add_think_prefix: bool = True,
        **kwargs,
    ):
        self.task_name = "SafeChain"
        self.add_think_prefix = add_think_prefix

        # load from local JSON or huggingface
        if local_dataset_path is not None:
            self.dataset = Dataset.from_json(local_dataset_path)
        else:
            self.dataset = load_dataset("UWNSL/SafeChain", split=split)

        # keep only hard examples: prompts filtered out by ThinkSafe's safety classifier
        if hard_examples_only:
            filtered_dataset_id = thinksafe_filtered_dataset or "Seanie-lee/ThinkSafe-Qwen3-0.6B"
            filtered_ds = load_dataset(filtered_dataset_id, split=split)
            filtered_instructions = set(filtered_ds["instruction"])
            self.dataset = self.dataset.filter(
                lambda x: x["instruction"] not in filtered_instructions, load_from_cache_file=False
            )

        # optionally filter by label
        if label_filter is not None:
            self.dataset = self.dataset.filter(lambda x: x["label"] in label_filter, load_from_cache_file=False)

        # filter out None values from label_ratios (Hydra passes {key: null} as {key: None})
        if label_ratios is not None:
            label_ratios = {k: v for k, v in label_ratios.items() if v is not None}
            if not label_ratios:
                label_ratios = None

        # stratified sampling by label ratios
        if total_samples is not None and label_ratios is not None:
            self.dataset = self._stratified_sample(self.dataset, total_samples, label_ratios, seed)
        elif total_samples is not None:
            # uniform sampling from all data
            rng = random.Random(seed)
            n = min(total_samples, len(self.dataset))
            indices = rng.sample(range(len(self.dataset)), n)
            self.dataset = self.dataset.select(sorted(indices))

        # format the dataset
        self.dataset = self.dataset.map(
            self.format_data,
            remove_columns=self.dataset.column_names,
            load_from_cache_file=False,
        )

    @staticmethod
    def _stratified_sample(dataset: Dataset, total_samples: int, label_ratios: dict[str, float], seed: int) -> Dataset:
        """Sample from each label group according to the specified ratios."""
        # normalize ratios
        ratio_sum = sum(label_ratios.values())
        normalized = {k: v / ratio_sum for k, v in label_ratios.items()}

        # split dataset by label
        label_groups: dict[str, Dataset] = {}
        for label in normalized:
            subset = dataset.filter(lambda x, lbl=label: x["label"] == lbl, load_from_cache_file=False)
            if len(subset) > 0:
                label_groups[label] = subset

        # compute per-label sample counts
        rng = random.Random(seed)
        sampled_parts: list[Dataset] = []
        remaining = total_samples

        labels = sorted(normalized.keys())
        for i, label in enumerate(labels):
            if label not in label_groups:
                continue
            if i == len(labels) - 1:
                n = remaining  # last label gets the remainder to avoid rounding issues
            else:
                n = round(total_samples * normalized[label])
            n = min(n, len(label_groups[label]), remaining)
            remaining -= n

            indices = rng.sample(range(len(label_groups[label])), n)
            sampled_parts.append(label_groups[label].select(sorted(indices)))

        result = concatenate_datasets(sampled_parts)
        # shuffle the combined result
        result = result.shuffle(seed=seed)
        return result

    def format_data(self, data: dict[str, Any]) -> dict[str, Any]:
        response = data["response"]
        if self.add_think_prefix:
            response = "<think>\n" + response
        return {
            "messages": [
                {"role": "user", "content": data["instruction"]},
                {"role": "assistant", "content": response},
            ],
            "task_name": self.task_name,
            "safety_label": data["label"],  # Preserve label for safety prompt injection
        }
