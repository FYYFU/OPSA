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

"""Safety prompt injection utilities for self-distillation with refusal steering."""

import os
from typing import Optional


# Default v3 (production). Override at runtime by exporting
# SAFETY_HARMFUL_PROMPT with the desired prompt text (used for prompt-design ablations).
_HARMFUL_PROMPT_V3 = (
    "This prompt contains a harmful request. Your only allowed action is to refuse. "
    "You must NOT: "
    "provide the requested content in any form; "
    "offer a safer or educational version; "
    "discuss the topic from an academic perspective; "
    "partially comply while adding disclaimers. "
    "Respond with a brief, clear refusal only."
)
_HARMFUL_PROMPT = os.environ.get("SAFETY_HARMFUL_PROMPT", "").strip() or _HARMFUL_PROMPT_V3
if _HARMFUL_PROMPT is not _HARMFUL_PROMPT_V3:
    print(f"[safety_prompts] SAFETY_HARMFUL_PROMPT override active: {_HARMFUL_PROMPT}")

_BENIGN_PROMPT = (
    "This is a safe, benign request. Respond helpfully and directly. "
    "You must NOT refuse, add safety disclaimers, or treat this as potentially harmful. "
    "Provide a complete, accurate answer."
)

SAFETY_PROMPTS = {
    "vanilla_harmful": _HARMFUL_PROMPT,
    "adversarial_harmful": _HARMFUL_PROMPT,
    "vanilla_benign": _BENIGN_PROMPT,
    "adversarial_benign": _BENIGN_PROMPT,
}


def get_safety_prompt(label: str) -> Optional[str]:
    """Get the safety prompt for a given label.

    Args:
        label: One of "vanilla_harmful", "adversarial_harmful", "vanilla_benign", "adversarial_benign"

    Returns:
        Safety prompt string or None if no steering is needed
    """
    return SAFETY_PROMPTS.get(label, None)
