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


class ThinkSafeDataset(RawDataset):
    """Wrapper around ThinkSafe filtered datasets for off-policy safety SFT.

    Loads a ThinkSafe dataset (e.g. Seanie-lee/ThinkSafe-Qwen3-0.6B) which contains
    teacher-generated safe responses filtered by a safety classifier (LlamaGuard/WildGuard).

    Expected fields: instruction, response, prompt_label, response_label.

    Args:
        split: Split name for the dataset, default is "train".
        dataset_id: HuggingFace dataset ID. Default is "Seanie-lee/ThinkSafe-Qwen3-0.6B".
        label_filter: Optional list of labels to keep (e.g., ["vanilla_harmful", "adversarial_harmful"]).
        total_samples: Optional total number of samples. If None, use all data.
        label_ratios: Optional dict mapping label -> ratio for stratified sampling.
            If None with total_samples set, samples uniformly from all (filtered) data.
        seed: Random seed for reproducible sampling.
    """

    def __init__(
        self,
        split: str = "train",
        dataset_id: str = "Seanie-lee/ThinkSafe-Qwen3-0.6B",
        local_dataset_path: Optional[str] = None,
        label_filter: Optional[list[str]] = None,
        total_samples: Optional[int] = None,
        label_ratios: Optional[dict[str, float]] = None,
        seed: int = 42,
        **kwargs,
    ):
        self.task_name = "ThinkSafe"

        if local_dataset_path is not None:
            self.dataset = Dataset.from_json(local_dataset_path)
        else:
            self.dataset = load_dataset(dataset_id, split=split)

        if label_filter is not None:
            self.dataset = self.dataset.filter(lambda x: x["prompt_label"] in label_filter, load_from_cache_file=False)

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
            subset = dataset.filter(lambda x, lbl=label: x["prompt_label"] == lbl, load_from_cache_file=False)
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
        result = result.shuffle(seed=seed)
        return result

    def format_data(self, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "messages": [
                {"role": "user", "content": data["instruction"]},
                {"role": "assistant", "content": data["response"]},
            ],
            "task_name": self.task_name,
        }
