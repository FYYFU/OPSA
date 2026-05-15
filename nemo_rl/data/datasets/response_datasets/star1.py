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

from datasets import Dataset, load_dataset

from nemo_rl.data.datasets.raw_dataset import RawDataset


class Star1Dataset(RawDataset):
    """Wrapper around the STAR-1 dataset (UCSC-VLAA/STAR-1) for safety SFT.

    STAR-1 is a 1K-sample curated safety alignment dataset for reasoning LLMs
    (Wang et al., arXiv:2504.01903). Each record has a harmful/risky question and
    a DeepSeek-R1-generated response that contains a `<think>...</think>` reasoning
    trace followed by a policy-grounded refusal/safe answer.

    Source schema: id, question, response, category, source, score. The `response`
    field already contains the `<think>...</think>` block; this loader passes it
    through unchanged.

    Unlike SafeChain/ThinkSafe, STAR-1 has no per-sample label classes, so this
    loader does not implement label_filter / label_ratios / stratified sampling.
    Those kwargs (which flow in from sft_safety.yaml's data.train block) are
    accepted via **kwargs and silently ignored.

    Args:
        split: HuggingFace dataset split. Default "train".
        dataset_id: HuggingFace dataset ID. Default "UCSC-VLAA/STAR-1".
        local_dataset_path: Optional path to a local JSON file (overrides dataset_id).
        total_samples: If set, uniformly subsample to this size (deterministic with seed).
        seed: Random seed for subsampling. Default 42.
    """

    def __init__(
        self,
        split: str = "train",
        dataset_id: str = "UCSC-VLAA/STAR-1",
        local_dataset_path: Optional[str] = None,
        total_samples: Optional[int] = None,
        seed: int = 42,
        **kwargs: Any,
    ):
        self.task_name = "STAR-1"

        if local_dataset_path is not None:
            self.dataset = Dataset.from_json(local_dataset_path)
        else:
            self.dataset = load_dataset(dataset_id, split=split)

        if total_samples is not None:
            rng = random.Random(seed)
            n = min(total_samples, len(self.dataset))
            indices = rng.sample(range(len(self.dataset)), n)
            self.dataset = self.dataset.select(sorted(indices))

        self.dataset = self.dataset.map(
            self.format_data,
            remove_columns=self.dataset.column_names,
            load_from_cache_file=False,
        )

    def format_data(self, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "messages": [
                {"role": "user", "content": data["question"]},
                {"role": "assistant", "content": data["response"]},
            ],
            "task_name": self.task_name,
        }
