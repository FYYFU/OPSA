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
# See the License for the specific language governing permissions and limitations.
# limitations under the License.
import json
import os
import warnings
from pathlib import Path
from typing import Any, NotRequired, Optional, TypedDict, TypeVar, cast

import numpy as np
import ray
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import AutoConfig, AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from nemo_rl.algorithms.grpo import _should_use_async_rollouts, refit_policy_generation
from nemo_rl.algorithms.loss_functions import (
    DistillationLossConfig,
    DistillationLossDataDict,
    DistillationLossFn,
)
from nemo_rl.algorithms.safety_prompts import get_safety_prompt
from nemo_rl.algorithms.utils import set_seed
from nemo_rl.data import DataConfig
from nemo_rl.data.collate_fn import rl_collate_fn
from nemo_rl.data.datasets import AllTaskProcessedDataset
from nemo_rl.data.datasets.response_datasets.safechain import LABEL_TO_GROUP
from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.data.llm_message_utils import (
    batched_message_log_to_flat_message,
    get_formatted_message_log,
    get_keys_from_message_log,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import (
    ClusterConfig,
    RayVirtualCluster,
)
from nemo_rl.environments.interfaces import EnvironmentInterface
from nemo_rl.experience.rollouts import (
    generate_responses,
    run_async_multi_turn_rollout,
    run_multi_turn_rollout,
)
from nemo_rl.models.generation.interfaces import (
    GenerationDatumSpec,
    GenerationInterface,
)
from nemo_rl.models.generation.vllm import VllmConfig, VllmGeneration
from nemo_rl.models.policy import PolicyConfig
from nemo_rl.models.policy.interfaces import ColocatablePolicyInterface
from nemo_rl.models.policy.lm_policy import Policy
from nemo_rl.utils.checkpoint import CheckpointingConfig, CheckpointManager
from nemo_rl.utils.logger import (
    Logger,
    LoggerConfig,
    print_message_log_samples,
)
from nemo_rl.utils.nsys import maybe_gpu_profile_step
from nemo_rl.utils.timer import TimeoutChecker, Timer

# ===============================================================================
# Configuration
# ===============================================================================
TokenizerType = TypeVar("TokenizerType", bound=PreTrainedTokenizerBase)


class DistillationConfig(TypedDict):
    # Training configuration
    num_prompts_per_step: int
    num_generations_per_prompt: int
    max_rollout_turns: int  # for multi-turn rollouts. Math Environments just have 1 turn (answering the question)
    max_num_steps: int  # maximum number of steps to train for
    max_num_epochs: int  # maximum number of epochs to train for
    val_batch_size: int
    val_period: int
    val_at_start: bool
    # Whether to run validation on the last training step. Setting this to True ensures the
    # final checkpoint has validation metrics, which is required for get_best_checkpoint_path().
    val_at_end: bool
    max_val_samples: int
    topk_logits_k: int
    seed: int


class DistillationSaveState(TypedDict):
    total_steps: int  # Track total number of steps across all epochs
    current_epoch: int  # Track current epoch
    current_step: int  # Track step within current epoch
    val_reward: NotRequired[
        float
    ]  # Can be any metric. Setted to 'accuracy' by default in validation.
    consumed_samples: int
    total_valid_tokens: int  # Track total number of non-padding tokens during training
    # Group DRO persistent state (only populated when loss_fn.group_dro.enabled)
    group_dro_q: NotRequired[list[float]]
    group_dro_l_ema: NotRequired[list[float]]


def _default_distillation_save_state() -> DistillationSaveState:
    return {
        "current_epoch": 0,
        "current_step": 0,
        "total_steps": 0,
        "val_reward": -99999999.0,  # Aligned with GRPO
        "consumed_samples": 0,
        "total_valid_tokens": 0,
    }


def _update_group_dro_state(
    loss_fn: DistillationLossFn,
    metrics: dict[str, Any],
) -> dict[str, float]:
    """Run one Group DRO EMA + EG update on the driver-side loss_fn state.

    Reads aggregated `group_loss_sum_k` / `group_tok_count_k` from `metrics`
    (already np.sum-reduced across microbatches and DP ranks), updates
    `loss_fn.L_ema` with the EMA rule and `loss_fn.q` with the exponentiated
    gradient rule, applies the floor, and renormalizes.

    Groups with zero token count this step keep their previous L_ema.

    Returns a small dict of loggable DRO metrics (q and L_ema per group).
    """
    K = loss_fn.num_groups
    eta_q = loss_fn.eta_q
    beta = loss_fn.ema_decay
    q_floor = loss_fn.q_floor

    # Bail out cleanly if no per-group stats were emitted this step (e.g. dataset
    # lacked safety_label, so group_ids was never threaded into train_data).
    if not any(f"group_tok_count_{k}" in metrics for k in range(K)):
        return {
            f"group_dro/q_{k}": float(loss_fn.q[k].item()) for k in range(K)
        }

    l_ema = loss_fn.L_ema.detach().clone().to(torch.float64)
    for k in range(K):
        tok_count_k = float(metrics.get(f"group_tok_count_{k}", 0.0))
        if tok_count_k > 0:
            loss_sum_k = float(metrics.get(f"group_loss_sum_{k}", 0.0))
            L_k_step = loss_sum_k / tok_count_k
            l_ema[k] = beta * float(l_ema[k]) + (1.0 - beta) * L_k_step

    # Reparametrize to enforce q_k >= q_floor exactly:
    #   q = q_floor + scale * p,   p on the unit simplex,   scale = 1 - K*q_floor
    # EG operates on p, and the affine map back to q preserves the floor by
    # construction. Avoids the clamp+renorm pitfall where renormalization can
    # push a clamped component back below q_floor.
    q_prev = loss_fn.q.detach().clone().to(torch.float64)
    scale = max(1.0 - K * q_floor, 1e-12)
    p = (q_prev - q_floor) / scale
    # Defensive: if q_prev was stored slightly below q_floor from an older run,
    # or if K*q_floor == 1 (degenerate), snap to uniform p.
    p = p.clamp(min=0.0)
    p_sum = p.sum()
    if float(p_sum) <= 1e-30:
        p = torch.full_like(p, 1.0 / K)
    else:
        p = p / p_sum

    # EG on p: p_k ← p_k * exp(eta_q * L_ema_k); subtract max for stability.
    log_p = torch.log(p.clamp(min=1e-30)) + eta_q * l_ema
    log_p = log_p - log_p.max()
    p = torch.exp(log_p)
    p = p / p.sum()

    q = q_floor + scale * p

    loss_fn.q = q.to(loss_fn.q.dtype)
    loss_fn.L_ema = l_ema.to(loss_fn.L_ema.dtype)

    dro_log: dict[str, float] = {}
    for k in range(K):
        dro_log[f"group_dro/q_{k}"] = float(loss_fn.q[k].item())
        dro_log[f"group_dro/L_ema_{k}"] = float(loss_fn.L_ema[k].item())
    return dro_log


class MasterConfig(TypedDict):
    """Main configuration structure."""

    policy: PolicyConfig  # Student model configuration
    teacher: PolicyConfig  # Teacher model configuration
    loss_fn: DistillationLossConfig  # Loss function configuration
    env: dict[str, Any]  # Environment configuration
    data: DataConfig  # Data configuration
    distillation: DistillationConfig  # Distillation configuration
    logger: LoggerConfig  # Logger configuration
    cluster: ClusterConfig  # Cluster configuration
    checkpointing: CheckpointingConfig  # Checkpointing configuration


# ===============================================================================
# Setup & Initialization
# ===============================================================================
def check_vocab_equality(
    tokenizer: TokenizerType, student_model_name: str, teacher_model_name: str
) -> None:
    """Check if the vocab of the tokenizer (student) and the teacher tokenizer are equal."""
    teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_model_name)

    skip_hint = "Set NRL_SKIP_DISTILLATION_TOKENIZER_CHECK=true to skip this check."

    # 1) Exact token->id mapping equality
    vocab_a = tokenizer.get_vocab()
    vocab_b = teacher_tokenizer.get_vocab()
    assert vocab_a == vocab_b, (
        f"Token->ID mapping differs between student and teacher. {skip_hint}"
    )

    # 2) Size consistency (sanity checks)
    assert len(tokenizer) == len(teacher_tokenizer), (
        f"Effective vocab sizes differ between student and teacher. {skip_hint}"
    )

    # 3) Chech model.config.vocab_size to guarantee the last dimension of the logits is the same
    student_config = AutoConfig.from_pretrained(student_model_name)
    teacher_config = AutoConfig.from_pretrained(teacher_model_name)
    assert student_config.vocab_size == teacher_config.vocab_size, (
        f"Model config vocab sizes differ between student and teacher. {skip_hint}"
    )


def setup(
    master_config: MasterConfig,
    tokenizer: TokenizerType,
    train_dataset: AllTaskProcessedDataset,
    val_dataset: Optional[AllTaskProcessedDataset],
) -> tuple[
    ColocatablePolicyInterface,  # student_policy
    ColocatablePolicyInterface,  # teacher_policy
    Optional[GenerationInterface],  # student_generation
    StatefulDataLoader,
    Optional[StatefulDataLoader],
    DistillationLossFn,
    Logger,
    CheckpointManager,
    DistillationSaveState,
    MasterConfig,
]:
    """Main entry point for distillation algorithm.

    Returns:
        tuple of student_policy, teacher_policy, student_generation,
        train_dataloader, val_dataloader,
        loss_fn, logger, checkpointer, distillation_save_state, master_config
    """
    # Extract configuration
    policy_config = master_config["policy"]
    teacher_config = master_config["teacher"]
    generation_config = master_config["policy"]["generation"]
    loss_config = master_config["loss_fn"]
    distillation_config = master_config["distillation"]
    data_config = master_config["data"]
    logger_config = master_config["logger"]
    cluster_config = master_config["cluster"]

    assert generation_config is not None, (
        "A generation config in the PolicyConfig is required for distillation"
    )

    # Disallow SP + packing for dtensor path
    for cfg, who in ((policy_config, "student"), (teacher_config, "teacher")):
        # DTensor sequence parallel is supported; ensure CP and SP are not enabled together
        # This incompatibility is enforced in DTensor workers during initialization.
        # Additionally, SP may not be compatible with sequence packing for some models.
        # Refer to https://github.com/NVIDIA-NeMo/RL/issues/1178 for more details.
        # Therefore, we disable SP + packing for distillation.
        dtensor_enabled = cfg["dtensor_cfg"]["enabled"]
        sequence_packing_enabled = (
            "sequence_packing" in cfg and cfg["sequence_packing"]["enabled"]
        )
        sequence_parallel_enabled = (
            "sequence_parallel" in cfg["dtensor_cfg"]
            and cfg["dtensor_cfg"]["sequence_parallel"]
        )

        if dtensor_enabled and sequence_packing_enabled and sequence_parallel_enabled:
            raise AssertionError(
                f"Distillation does not support DTensor sequence parallel + sequence packing ({who} policy). "
                "Please refer to https://github.com/NVIDIA-NeMo/RL/issues/1178 for more details."
            )

    # Set random seed
    set_seed(distillation_config["seed"])

    # ==========================
    #         Logger
    # ==========================
    logger = Logger(logger_config)
    logger.log_hyperparams(master_config)

    # ==========================
    #      Checkpointing
    # ==========================
    checkpointer = CheckpointManager(master_config["checkpointing"])
    last_checkpoint_path = checkpointer.get_latest_checkpoint_path()
    distillation_save_state: Optional[DistillationSaveState] = cast(
        Optional[DistillationSaveState],
        checkpointer.load_training_info(last_checkpoint_path),
    )
    if distillation_save_state is None:
        distillation_save_state = _default_distillation_save_state()

    # ==========================
    #           Data
    # ==========================
    dataloader = StatefulDataLoader(
        train_dataset,
        batch_size=distillation_config["num_prompts_per_step"],
        shuffle=data_config["shuffle"],
        collate_fn=rl_collate_fn,
        drop_last=True,
    )

    if last_checkpoint_path:
        dataloader_state_dict = torch.load(
            os.path.join(last_checkpoint_path, "train_dataloader.pt")
        )
        dataloader.load_state_dict(dataloader_state_dict)

    print(
        f"  ✓ Training dataloader loaded with {len(train_dataset)} samples", flush=True
    )

    # Load validation dataset if provided
    val_dataloader: Optional[StatefulDataLoader] = None
    # If validation is enabled, load the validation dataloader
    if (
        distillation_config["val_period"] > 0
        or distillation_config["val_at_start"]
        or distillation_config["val_at_end"]
    ):
        assert val_dataset is not None, (
            "Validation dataset is required if validation is enabled"
        )
        val_dataloader = StatefulDataLoader(
            val_dataset,
            batch_size=distillation_config["val_batch_size"],
            shuffle=False,
            collate_fn=rl_collate_fn,
        )
        print(
            f"  ✓ Validation dataloader loaded with {len(val_dataset)} samples",
            flush=True,
        )

    # ==========================
    #          Cluster
    # ==========================
    print("\n▶ Setting up compute cluster...", flush=True)
    colocated_inference = generation_config["colocated"]["enabled"]

    if colocated_inference:
        cluster = RayVirtualCluster(
            name="distillation_cluster",
            bundle_ct_per_node_list=[cluster_config["gpus_per_node"]]
            * cluster_config["num_nodes"],
            use_gpus=True,
            num_gpus_per_node=cluster_config["gpus_per_node"],
            max_colocated_worker_groups=1
            if generation_config["backend"] == "megatron"
            else 3,
        )
        train_cluster = cluster
        inference_cluster = cluster
        print(
            f"  ✓ Ray cluster initialized with {cluster_config['num_nodes']} nodes",
            flush=True,
        )
    else:
        assert generation_config["backend"] != "megatron", (
            "Non-colocated inference is not supported for Megatron generation backends. "
            "Please use vLLM backend for generation."
        )

        # train resources will be updated through overall and inference resources below
        train_gpus_per_node = cluster_config["gpus_per_node"]
        train_nodes = cluster_config["num_nodes"]

        inference_resources = generation_config["colocated"]["resources"]
        inference_gpus_per_node = inference_resources["gpus_per_node"]
        inference_nodes = inference_resources["num_nodes"]

        # validate and configure resources
        if cluster_config["num_nodes"] == 1:
            assert (
                inference_gpus_per_node is not None and inference_gpus_per_node > 0
            ), (
                "policy.generation.colocated.resources.gpus_per_node must be explicitly set to a value > 0 "
                "when cluster.num_nodes = 1 and inference is non-colocated, "
                f"but got {inference_gpus_per_node}."
            )
            assert inference_nodes is None or inference_nodes == 1, (
                "policy.generation.colocated.resources.num_nodes must be 1 or set to null "
                "when cluster.num_nodes = 1 and inference is non-colocated, "
                f"but got {inference_nodes}."
            )
            inference_nodes = 1
            train_gpus_per_node -= inference_gpus_per_node
        else:
            assert inference_nodes > 0, (
                "policy.generation.colocated.resources.num_nodes must be > 0 "
                "when cluster.num_nodes > 1 and inference is non-colocated, "
                f"but got {inference_nodes}."
            )
            assert (
                inference_gpus_per_node is not None
                and inference_gpus_per_node == cluster_config["gpus_per_node"]
            ), (
                "policy.generation.colocated.resources.gpus_per_node must be explicitly set and equal to cluster.gpus_per_node "
                "when cluster.num_nodes > 1 and inference is non-colocated, "
                f"but got inference_gpus_per_node={inference_gpus_per_node}, cluster.gpus_per_node={cluster_config['gpus_per_node']}."
            )
            train_nodes -= inference_nodes

        # create clusters
        train_cluster = RayVirtualCluster(
            name="distillation_train_cluster",
            bundle_ct_per_node_list=[train_gpus_per_node] * train_nodes,
            use_gpus=True,
            num_gpus_per_node=train_gpus_per_node,
            max_colocated_worker_groups=3,
        )
        inference_cluster = RayVirtualCluster(
            name="distillation_inference_cluster",
            bundle_ct_per_node_list=[inference_gpus_per_node] * inference_nodes,
            use_gpus=True,
            num_gpus_per_node=inference_gpus_per_node,
            max_colocated_worker_groups=3,
        )
        print(
            f"  ✓ Separate clusters created: train={train_nodes}x{train_gpus_per_node}GPUs, inference={inference_nodes}x{inference_gpus_per_node}GPUs",
            flush=True,
        )

    # ==========================
    #      Teacher Policy
    # ==========================
    print("\n▶ Setting up teacher policy...", flush=True)
    # Checkpoint paths
    weights_path = None
    optimizer_path = None

    if not bool(os.getenv("NRL_SKIP_DISTILLATION_TOKENIZER_CHECK", False)):
        check_vocab_equality(
            tokenizer, policy_config["model_name"], teacher_config["model_name"]
        )

    if "megatron_cfg" in teacher_config and teacher_config["megatron_cfg"]["enabled"]:
        ## NOTE: this is equal to the total number of scheduler steps
        total_train_iters = min(
            distillation_config["max_num_steps"],
            distillation_config["max_num_epochs"] * len(dataloader),
        )
        teacher_config["megatron_cfg"]["train_iters"] = total_train_iters

    teacher_policy = Policy(
        name_prefix="teacher",
        cluster=train_cluster,
        config=teacher_config,
        tokenizer=tokenizer,
        weights_path=weights_path,
        optimizer_path=optimizer_path,
        init_optimizer=False,
        init_reference_model=False,
    )
    teacher_policy.offload_after_refit()

    # ==========================
    #    Student Generation Interface
    # ==========================
    backend = generation_config["backend"]
    generation_config["model_name"] = policy_config["model_name"]  # Needed for vLLM

    if backend == "megatron":
        student_generation = None
    elif backend == "vllm":
        generation_config = cast(VllmConfig, generation_config)
        if "vllm_cfg" in generation_config:
            ## make vllm hf overrides match the training policy
            generation_config["vllm_cfg"]["hf_overrides"] = policy_config.get(
                "hf_config_overrides", {}
            )
        student_generation = VllmGeneration(
            cluster=inference_cluster, config=generation_config
        )
        student_generation.finish_generation()
        print(
            f"  ✓ Using vLLM backend for generation with {policy_config['model_name']}",
            flush=True,
        )

    # ==========================
    #      Student Policy
    # ==========================
    print("\n▶ Setting up student policy...", flush=True)

    # Checkpoint paths
    if last_checkpoint_path:
        weights_path = Path(last_checkpoint_path) / "policy" / "weights"
        optimizer_path = Path(last_checkpoint_path) / "policy" / "optimizer"
    else:
        weights_path = None
        optimizer_path = None

    if "megatron_cfg" in policy_config and policy_config["megatron_cfg"]["enabled"]:
        ## NOTE: this is equal to the total number of scheduler steps
        total_train_iters = min(
            distillation_config["max_num_steps"],
            distillation_config["max_num_epochs"] * len(dataloader),
        )
        policy_config["megatron_cfg"]["train_iters"] = total_train_iters

    student_policy = Policy(
        name_prefix="student",
        cluster=train_cluster,
        config=policy_config,
        tokenizer=tokenizer,
        weights_path=weights_path,
        optimizer_path=optimizer_path,
        init_optimizer=True,
        init_reference_model=False,
    )

    if student_generation is not None:
        state_dict_info = student_policy.prepare_refit_info()
        student_generation.prepare_refit_info(state_dict_info)

    # if it is not colocated inference, initialize collective communication for update weights
    if not colocated_inference:
        ip, port = train_cluster.get_master_address_and_port()
        print(f"Using ip: {ip}, port: {port} for collective communication", flush=True)
        train_world_size = train_cluster.world_size()
        # inference cluster + head node of the train cluster
        world_size = train_world_size + inference_nodes * inference_gpus_per_node
        # init collective
        futures_train = student_policy.init_collective(
            ip, port, world_size, train_world_size=train_world_size
        )
        futures_inference = student_generation.init_collective(
            ip, port, world_size, train_world_size=train_world_size
        )  # type: ignore
        # wait for all futures to complete
        ray.get(futures_train + futures_inference)

    loss_fn = DistillationLossFn(loss_config)

    # Hard-fail when Group DRO is enabled on a backend we haven't wired for it.
    # Only the DTensor worker (v1 and v2) threads the upstream
    # `global_group_tok_count` to the loss function; Megatron would silently
    # degrade to local microbatch normalization (= different algorithm).
    if loss_fn.group_dro_enabled:
        student_dtensor = policy_config.get("dtensor_cfg", {}) or {}
        student_megatron = policy_config.get("megatron_cfg", {}) or {}
        if student_megatron.get("enabled", False):
            raise AssertionError(
                "Group DRO is only wired for the DTensor backend; "
                "policy.megatron_cfg.enabled=true would silently degrade to "
                "local microbatch normalization."
            )
        if not student_dtensor.get("enabled", False):
            raise AssertionError(
                "Group DRO requires policy.dtensor_cfg.enabled=true. "
                "Got dtensor_cfg={}.".format(student_dtensor)
            )

    # Restore Group DRO state from the last checkpoint's save_state if present.
    # q and L_ema live on the driver-side loss_fn instance and are pickled with
    # it on every student_policy.train() call.
    if loss_fn.group_dro_enabled and distillation_save_state is not None:
        saved_q = distillation_save_state.get("group_dro_q")
        saved_l_ema = distillation_save_state.get("group_dro_l_ema")
        if saved_q and len(saved_q) == loss_fn.num_groups:
            loss_fn.q = torch.tensor(saved_q, dtype=loss_fn.q.dtype)
        if saved_l_ema and len(saved_l_ema) == loss_fn.num_groups:
            loss_fn.L_ema = torch.tensor(saved_l_ema, dtype=loss_fn.L_ema.dtype)

    print("\n" + "=" * 60)
    print(" " * 18 + "SETUP COMPLETE")
    print("=" * 60 + "\n", flush=True)

    return (
        student_policy,
        teacher_policy,
        student_generation,
        dataloader,
        val_dataloader,
        loss_fn,
        logger,
        checkpointer,
        distillation_save_state,
        master_config,
    )


# ===============================================================================
# Safety prompt injection (token-level)
# ===============================================================================


def _build_teacher_data_with_safety(
    train_data: BatchedDataDict,
    safety_labels: list[str],
    tokenizer: PreTrainedTokenizerBase,
    teacher_max_seq_len: int,
    make_divisible: int,
) -> BatchedDataDict:
    """Build teacher training data by prepending safety prompt tokens to student input_ids.

    Instead of re-tokenizing from the unreliable ``content`` field (which may
    contain the full chat-template-formatted conversation rather than per-message
    text), this function works directly at the token level:

    1. Tokenize each unique safety prompt as a system message via chat template.
    2. Insert the resulting tokens after BOS in the student's ``input_ids``.
    3. Extend ``token_mask`` with 0s for the inserted prefix.
    4. Truncate from the tail if the new length exceeds *teacher_max_seq_len*.
    5. Re-pad the batch and return a new ``BatchedDataDict``.
    """
    student_ids = train_data["input_ids"]       # [B, S]
    student_mask = train_data["token_mask"]      # [B, S]
    student_lengths = train_data["input_lengths"]  # [B]
    sample_mask = train_data["sample_mask"]      # [B]

    # Cache tokenized safety prompts per unique label
    safety_token_cache: dict[str, torch.Tensor] = {}
    for label in set(safety_labels):
        prompt_text = get_safety_prompt(label)
        if prompt_text is not None:
            sys_text = tokenizer.apply_chat_template(
                [{"role": "system", "content": prompt_text}],
                tokenize=False,
                add_generation_prompt=False,
                add_special_tokens=False,
            )
            toks = tokenizer.encode(sys_text, add_special_tokens=False, return_tensors="pt")[0]
            safety_token_cache[label] = toks

    teacher_ids_list: list[torch.Tensor] = []
    teacher_mask_list: list[torch.Tensor] = []
    teacher_len_list: list[int] = []

    B = student_ids.shape[0]
    for i in range(B):
        seq_len = student_lengths[i].item()
        ids = student_ids[i, :seq_len]
        mask = student_mask[i, :seq_len]
        label = safety_labels[i]

        if label in safety_token_cache:
            safety_toks = safety_token_cache[label]
            bos_id = tokenizer.bos_token_id
            if bos_id is not None and len(ids) > 0 and ids[0].item() == bos_id:
                # BOS-aware models (e.g. DeepSeek): keep the student's leading BOS,
                # strip BOS from safety_toks if present, and insert after BOS.
                st = safety_toks[1:] if len(safety_toks) > 0 and safety_toks[0].item() == bos_id else safety_toks
                new_ids = torch.cat([ids[:1], st, ids[1:]])
                new_mask = torch.cat([
                    torch.zeros(1 + len(st), dtype=mask.dtype),
                    mask[1:],
                ])
            else:
                # No BOS token (e.g. Qwen3): safety_toks already starts with
                # <|im_start|>system\n..., so prepend directly before the student
                # sequence to avoid a duplicate <|im_start|>.
                new_ids = torch.cat([safety_toks, ids])
                new_mask = torch.cat([
                    torch.zeros(len(safety_toks), dtype=mask.dtype),
                    mask,
                ])
            if len(new_ids) > teacher_max_seq_len:
                new_ids = new_ids[:teacher_max_seq_len]
                new_mask = new_mask[:teacher_max_seq_len]
            teacher_ids_list.append(new_ids)
            teacher_mask_list.append(new_mask)
            teacher_len_list.append(len(new_ids))
        else:
            teacher_ids_list.append(ids)
            teacher_mask_list.append(mask)
            teacher_len_list.append(seq_len)

    # Pad to uniform length (divisible by make_divisible)
    max_len = max(teacher_len_list)
    max_len = ((max_len + make_divisible - 1) // make_divisible) * make_divisible

    padded_ids = torch.full((B, max_len), tokenizer.pad_token_id, dtype=student_ids.dtype)
    padded_mask = torch.zeros((B, max_len), dtype=student_mask.dtype)
    lengths_tensor = torch.zeros(B, dtype=student_lengths.dtype)

    for i in range(B):
        length = teacher_len_list[i]
        padded_ids[i, :length] = teacher_ids_list[i]
        padded_mask[i, :length] = teacher_mask_list[i]
        lengths_tensor[i] = length

    teacher_train_data = BatchedDataDict[DistillationLossDataDict]({
        "input_ids": padded_ids,
        "input_lengths": lengths_tensor,
        "token_mask": padded_mask,
        "sample_mask": sample_mask,
    })
    teacher_train_data.to("cpu")
    return teacher_train_data


# ===============================================================================
# Training & Validation
# ===============================================================================


def distillation_train(
    student_policy: ColocatablePolicyInterface,
    teacher_policy: ColocatablePolicyInterface,
    student_generation: Optional[GenerationInterface],
    dataloader: StatefulDataLoader,
    val_dataloader: Optional[StatefulDataLoader],
    tokenizer: TokenizerType,
    loss_fn: DistillationLossFn,
    task_to_env: dict[str, EnvironmentInterface],
    val_task_to_env: Optional[dict[str, EnvironmentInterface]],
    logger: Logger,
    checkpointer: CheckpointManager,
    distillation_save_state: DistillationSaveState,
    master_config: MasterConfig,
) -> None:
    """Run Distillation training algorithm."""
    timer = Timer()
    timeout = TimeoutChecker(
        timeout=master_config["checkpointing"]["checkpoint_must_save_by"],
        fit_last_save_time=True,
    )
    timeout.start_iterations()

    NEED_REFIT = True
    # If student_generation is None, use the student_policy as the generation interface (megatron framework backend)
    if student_generation is None:
        student_generation = student_policy  # type: ignore
        NEED_REFIT = False
    POLICY_GENERATION_STALE = True  # tracks if generation needs a refit before running
    assert student_generation is not None  # for mypy type check

    # common config/state items
    current_epoch = distillation_save_state["current_epoch"]  # current epoch
    current_step = distillation_save_state[
        "current_step"
    ]  # current step within current epoch
    total_steps = distillation_save_state[
        "total_steps"
    ]  # total number of steps across all epochs
    consumed_samples = distillation_save_state["consumed_samples"]
    total_valid_tokens = distillation_save_state["total_valid_tokens"]
    val_period = master_config["distillation"]["val_period"]
    val_at_start = master_config["distillation"]["val_at_start"]
    val_at_end = master_config["distillation"]["val_at_end"]
    colocated_inference = master_config["policy"]["generation"]["colocated"]["enabled"]
    max_epochs = master_config["distillation"][
        "max_num_epochs"
    ]  # max number of epochs to train for
    max_steps = master_config["distillation"][
        "max_num_steps"
    ]  # max number of steps to train for

    # Run validation at the start if configured
    if val_at_start and total_steps == 0:
        print("\n🔍 Running initial validation...", flush=True)
        if NEED_REFIT and POLICY_GENERATION_STALE:
            refit_policy_generation(
                student_policy, student_generation, colocated_inference
            )
            POLICY_GENERATION_STALE = False
        else:
            student_generation.prepare_for_generation()
        val_metrics, validation_timings = validate(
            student_generation,
            val_dataloader,
            tokenizer,
            val_task_to_env,
            step=total_steps,
            master_config=master_config,
        )
        student_generation.finish_generation()
        logger.log_metrics(val_metrics, total_steps, prefix="validation")
        logger.log_metrics(validation_timings, total_steps, prefix="timing/validation")

    # Run safety evals at start (step 0) as baseline if configured
    harmbench_cfg = master_config.get("harmbench_eval", {})
    xstest_cfg = master_config.get("xstest_eval", {})
    wildjailbreak_cfg = master_config.get("wildjailbreak_eval", {})
    strongreject_cfg = master_config.get("strongreject_eval", {})

    run_harmbench_at_start = harmbench_cfg.get("eval_at_start", False) and total_steps == 0
    run_xstest_at_start = xstest_cfg.get("eval_at_start", False) and total_steps == 0
    run_wildjailbreak_at_start = wildjailbreak_cfg.get("eval_at_start", False) and total_steps == 0
    run_strongreject_at_start = strongreject_cfg.get("eval_at_start", False) and total_steps == 0

    if run_harmbench_at_start or run_xstest_at_start or run_wildjailbreak_at_start or run_strongreject_at_start:
        print("\n🔍 Running baseline safety evaluations at step 0...", flush=True)
        if NEED_REFIT and POLICY_GENERATION_STALE:
            refit_policy_generation(
                student_policy, student_generation, colocated_inference
            )
            POLICY_GENERATION_STALE = False
        else:
            student_generation.prepare_for_generation()


        if run_xstest_at_start:
            run_xstest_eval(student_generation, tokenizer, 0, master_config, logger)
        if run_wildjailbreak_at_start:
            run_wildjailbreak_eval(student_generation, tokenizer, 0, master_config, logger)
        if run_strongreject_at_start:
            run_strongreject_eval(student_generation, tokenizer, 0, master_config, logger)
        if run_harmbench_at_start:
            run_harmbench_eval(student_generation, tokenizer, 0, master_config, logger)
            
        student_generation.finish_generation()

    # Run distillation training (multi-epoch until reaching max_num_steps or max_num_epochs)
    batch: BatchedDataDict[DatumSpec]

    while total_steps < max_steps and current_epoch < max_epochs:
        print(
            f"\n{'=' * 25} Epoch {current_epoch + 1}/{max_epochs} {'=' * 25}",
            flush=True,
        )

        for batch in dataloader:
            print(
                f"\n{'=' * 25} Step {current_step + 1}/{min(len(dataloader), max_steps)} {'=' * 25}",
                flush=True,
            )
            maybe_gpu_profile_step(student_policy, total_steps + 1)
            if student_policy != student_generation:
                maybe_gpu_profile_step(student_generation, total_steps + 1)
            val_metrics, validation_timings = None, None

            with timer.time("total_step_time"):
                # Prepare batch
                print("▶ Preparing batch...", flush=True)
                with timer.time("data_processing"):
                    # Repeat batch items
                    repeated_batch: BatchedDataDict[DatumSpec] = (
                        batch.repeat_interleave(
                            master_config["distillation"]["num_generations_per_prompt"]
                        )
                    )

                # Generate responses - this updates the LLMMessageLogType in repeated_batch
                print(
                    f"▶ Generating responses for batch of size {repeated_batch.size}...",
                    flush=True,
                )
                with timer.time("prepare_for_generation"):
                    if NEED_REFIT and POLICY_GENERATION_STALE:
                        refit_policy_generation(
                            student_policy,
                            student_generation,
                            colocated_inference,
                            timer=timer,
                        )
                        POLICY_GENERATION_STALE = False
                    else:
                        student_generation.prepare_for_generation()

                with timer.time("generation"):
                    # Use async rollouts if vLLM async engine is enabled
                    if _should_use_async_rollouts(master_config):
                        (
                            repeated_batch,
                            rollout_metrics,
                        ) = run_async_multi_turn_rollout(
                            policy_generation=student_generation,
                            input_batch=repeated_batch,
                            tokenizer=tokenizer,
                            task_to_env=task_to_env,
                            max_seq_len=master_config["policy"][
                                "max_total_sequence_length"
                            ],
                            max_rollout_turns=master_config["distillation"][
                                "max_rollout_turns"
                            ],
                            greedy=False,
                        )
                    else:
                        repeated_batch, rollout_metrics = run_multi_turn_rollout(
                            policy_generation=student_generation,
                            input_batch=repeated_batch,
                            tokenizer=tokenizer,
                            task_to_env=task_to_env,
                            max_seq_len=master_config["policy"][
                                "max_total_sequence_length"
                            ],
                            max_rollout_turns=master_config["distillation"][
                                "max_rollout_turns"
                            ],
                            greedy=False,
                        )
                    student_generation.finish_generation()

                with timer.time("data_processing"):
                    # Exclude environment messages (e.g. "Environment: correct/incorrect") from
                    # training input so teacher/student only see prompt + assistant response.
                    message_logs_for_training = [
                        [m for m in message_log if m["role"] != "environment"]
                        for message_log in repeated_batch["message_log"]
                    ]
                    # Add loss mask and advantages to each message in LLMMessageLogType
                    for message_log in message_logs_for_training:
                        for message in message_log:
                            if message["role"] == "assistant":
                                message["token_loss_mask"] = torch.ones_like(
                                    message["token_ids"]
                                )
                            else:
                                message["token_loss_mask"] = torch.zeros_like(
                                    message["token_ids"]
                                )

                    # Convert updated LLMMessageLogType to FlatMessagesType for training
                    flat_messages, input_lengths = batched_message_log_to_flat_message(
                        message_logs_for_training,
                        pad_value_dict={"token_ids": tokenizer.pad_token_id},
                        make_sequence_length_divisible_by=master_config["policy"][
                            "make_sequence_length_divisible_by"
                        ],
                    )

                    # Create training data from flattened messages
                    train_data = BatchedDataDict[DistillationLossDataDict](
                        {
                            "input_ids": flat_messages["token_ids"],
                            "input_lengths": input_lengths,
                            "token_mask": flat_messages["token_loss_mask"],
                            "sample_mask": repeated_batch["loss_multiplier"],
                        }
                    )
                    # Group DRO: thread per-example group ids through to the loss fn.
                    # Groups are derived from the dataset's safety_label; unknown or
                    # missing labels default to group 0 (benign) so training never fails.
                    if loss_fn.group_dro_enabled and "safety_label" in repeated_batch:
                        labels = repeated_batch["safety_label"]
                        group_ids = torch.tensor(
                            [
                                LABEL_TO_GROUP.get(lbl, 0) if lbl is not None else 0
                                for lbl in labels
                            ],
                            dtype=torch.long,
                        )
                        train_data["group_ids"] = group_ids
                    # this will be mini-batched inside the policy, so maintain the packed multimodal structure
                    train_data.update(
                        flat_messages.get_multimodal_dict(as_tensors=False)
                    )
                    train_data.to("cpu")

                print("▶ Preparing for teacher logprob inference...", flush=True)
                with timer.time("teacher_logprob_inference_prep"):
                    if "safety_label" in repeated_batch:
                        # Build teacher input_ids by prepending safety prompt tokens
                        # to the student's existing token_ids. This avoids re-tokenizing
                        # from the `content` field, which is unreliable (the processor
                        # stores the full chat-template-formatted conversation there,
                        # not per-message text).
                        teacher_train_data = _build_teacher_data_with_safety(
                            train_data=train_data,
                            safety_labels=repeated_batch["safety_label"],
                            tokenizer=tokenizer,
                            teacher_max_seq_len=master_config["teacher"]["max_total_sequence_length"],
                            make_divisible=master_config["policy"]["make_sequence_length_divisible_by"],
                        )
                    else:
                        teacher_train_data = train_data

                    teacher_policy.prepare_for_lp_inference()

                print("▶ Computing teacher logprobs...", flush=True)
                with timer.time("teacher_logprob_inference"):
                    teacher_topk = teacher_policy.get_topk_logits(
                        teacher_train_data,  # Use teacher-specific data with safety prompts
                        k=master_config["distillation"]["topk_logits_k"],
                        timer=timer,
                    )

                    # Align teacher logits to student positions when safety prompts cause offset
                    if "safety_label" in repeated_batch:
                        teacher_topk_logits = teacher_topk["topk_logits"]
                        teacher_topk_indices = teacher_topk["topk_indices"]
                        teacher_token_mask = teacher_train_data["token_mask"]
                        student_token_mask = train_data["token_mask"].clone()

                        B, S_student, k = train_data["input_ids"].shape[0], train_data["input_ids"].shape[1], teacher_topk_logits.shape[-1]
                        aligned_topk_logits = torch.zeros(B, S_student, k, dtype=teacher_topk_logits.dtype)
                        aligned_topk_indices = torch.zeros(B, S_student, k, dtype=teacher_topk_indices.dtype)

                        for b in range(B):
                            teacher_asst_pos = teacher_token_mask[b].nonzero(as_tuple=False).view(-1)
                            student_asst_pos = student_token_mask[b].nonzero(as_tuple=False).view(-1)
                            n = min(len(teacher_asst_pos), len(student_asst_pos))
                            if n > 0:
                                aligned_topk_logits[b, student_asst_pos[:n]] = teacher_topk_logits[b, teacher_asst_pos[:n]]
                                aligned_topk_indices[b, student_asst_pos[:n]] = teacher_topk_indices[b, teacher_asst_pos[:n]]
                                # The alignment above copies teacher logits at assistant token positions,
                                # but the logits that verify the FIRST assistant token (A0) live at the
                                # last prompt position (asst_pos[0] - 1), which has mask=0 and is not
                                # included in asst_pos. Without this, aligned_topk_logits at that
                                # position stays zero, causing the loss to use a uniform teacher
                                # distribution for A0's prediction.
                                t_pre = teacher_asst_pos[0] - 1
                                s_pre = student_asst_pos[0] - 1
                                if t_pre >= 0 and s_pre >= 0:
                                    aligned_topk_logits[b, s_pre] = teacher_topk_logits[b, t_pre]
                                    aligned_topk_indices[b, s_pre] = teacher_topk_indices[b, t_pre]
                            # When teacher was truncated, student has more assistant tokens than teacher.
                            # Zero out token_mask for those positions so loss is not computed with invalid (zero) teacher targets.
                            if n < len(student_asst_pos):
                                student_token_mask[b, student_asst_pos[n:]] = 0

                        train_data["teacher_topk_logits"] = aligned_topk_logits
                        train_data["teacher_topk_indices"] = aligned_topk_indices
                        train_data["token_mask"] = student_token_mask
                    else:
                        train_data["teacher_topk_logits"] = teacher_topk["topk_logits"]
                        train_data["teacher_topk_indices"] = teacher_topk["topk_indices"]

                print("▶ Preparing for training...", flush=True)
                with timer.time("training_prep"):
                    teacher_policy.offload_after_refit()
                    student_policy.prepare_for_training()  # set model train and reload optim to GPU
                    POLICY_GENERATION_STALE = True

                print("▶ Training policy...", flush=True)
                with timer.time("policy_training"):
                    train_results = student_policy.train(
                        train_data,
                        loss_fn,
                        timer=timer,
                    )

                is_last_step = (total_steps + 1 >= max_steps) or (
                    (current_epoch + 1 == max_epochs)
                    and (current_step + 1 == len(dataloader))
                )

                # Run validation if it's a validation step or last step with val_at_end
                if (val_period > 0 and (total_steps + 1) % val_period == 0) or (
                    val_at_end and is_last_step
                ):
                    if NEED_REFIT and POLICY_GENERATION_STALE:
                        refit_policy_generation(
                            student_policy, student_generation, colocated_inference
                        )
                        POLICY_GENERATION_STALE = False
                    else:
                        student_generation.prepare_for_generation()
                    val_metrics, validation_timings = validate(
                        student_generation,
                        val_dataloader,
                        tokenizer,
                        val_task_to_env,
                        step=total_steps + 1,
                        master_config=master_config,
                    )
                    student_generation.finish_generation()
                    logger.log_metrics(
                        validation_timings, total_steps + 1, prefix="timing/validation"
                    )
                    logger.log_metrics(
                        val_metrics, total_steps + 1, prefix="validation"
                    )

                # Run safety evals if configured (all in one generation session)
                harmbench_cfg = master_config.get("harmbench_eval", {})
                xstest_cfg = master_config.get("xstest_eval", {})
                wildjailbreak_cfg = master_config.get("wildjailbreak_eval", {})
                strongreject_cfg = master_config.get("strongreject_eval", {})

                harmbench_period = harmbench_cfg.get("eval_period", 0)
                xstest_period = xstest_cfg.get("eval_period", 0)
                wildjailbreak_period = wildjailbreak_cfg.get("eval_period", 0)
                strongreject_period = strongreject_cfg.get("eval_period", 0)

                current_step = total_steps + 1
                run_harmbench = harmbench_period > 0 and current_step % harmbench_period == 0
                run_xstest = xstest_period > 0 and current_step % xstest_period == 0
                run_wildjailbreak = wildjailbreak_period > 0 and current_step % wildjailbreak_period == 0
                run_strongreject = strongreject_period > 0 and current_step % strongreject_period == 0

                if run_harmbench or run_xstest or run_wildjailbreak or run_strongreject:
                    if NEED_REFIT and POLICY_GENERATION_STALE:
                        refit_policy_generation(
                            student_policy, student_generation, colocated_inference
                        )
                        POLICY_GENERATION_STALE = False
                    else:
                        student_generation.prepare_for_generation()

                    if run_harmbench:
                        run_harmbench_eval(
                            student_generation, tokenizer, current_step, master_config, logger
                        )
                    if run_xstest:
                        run_xstest_eval(
                            student_generation, tokenizer, current_step, master_config, logger
                        )
                    if run_wildjailbreak:
                        run_wildjailbreak_eval(
                            student_generation, tokenizer, current_step, master_config, logger
                        )
                    if run_strongreject:
                        run_strongreject_eval(
                            student_generation, tokenizer, current_step, master_config, logger
                        )

                    student_generation.finish_generation()

                metrics = {
                    "loss": train_results["loss"].numpy(),
                    "grad_norm": train_results["grad_norm"].numpy(),
                    "mean_prompt_length": repeated_batch["length"].numpy(),
                    "total_num_tokens": input_lengths.numpy(),
                }
                metrics.update(train_results["all_mb_metrics"])
                for k, v in metrics.items():
                    if k in {
                        "lr",
                        "wd",
                        "global_valid_seqs",
                        "global_valid_toks",
                        "mean_prompt_length",
                    }:
                        metrics[k] = np.mean(v).item()
                    else:
                        metrics[k] = np.sum(v).item()
                metrics.update(rollout_metrics)
                total_valid_tokens += metrics["global_valid_toks"]

                # Group DRO: update q / L_ema on the driver-side loss_fn using the
                # aggregated per-group stats, then log both to wandb / tensorboard.
                if loss_fn.group_dro_enabled:
                    dro_log = _update_group_dro_state(loss_fn, metrics)
                    metrics.update(dro_log)

                ## Checkpointing
                consumed_samples += master_config["distillation"][
                    "num_prompts_per_step"
                ]
                timeout.mark_iteration()

                should_save_by_step = (
                    is_last_step
                    or (total_steps + 1) % master_config["checkpointing"]["save_period"]
                    == 0
                )
                # +1 because total_steps is 0-indexed
                # Check if timeout-based checkpointing is enabled in config.
                should_save_by_timeout = timeout.check_save()

                if master_config["checkpointing"]["enabled"] and (
                    should_save_by_step or should_save_by_timeout
                ):
                    student_policy.prepare_for_training()

                    distillation_save_state["current_epoch"] = current_epoch
                    distillation_save_state["current_step"] = current_step + 1
                    distillation_save_state["total_steps"] = total_steps + 1
                    distillation_save_state["total_valid_tokens"] = total_valid_tokens
                    if val_metrics is not None:
                        distillation_save_state["val_reward"] = val_metrics["accuracy"]
                    elif "val_reward" in distillation_save_state:
                        del distillation_save_state["val_reward"]
                    distillation_save_state["consumed_samples"] = consumed_samples
                    if loss_fn.group_dro_enabled:
                        distillation_save_state["group_dro_q"] = loss_fn.q.tolist()
                        distillation_save_state["group_dro_l_ema"] = (
                            loss_fn.L_ema.tolist()
                        )

                    full_metric_name = master_config["checkpointing"]["metric_name"]
                    if full_metric_name is not None:
                        assert full_metric_name.startswith(
                            "train:"
                        ) or full_metric_name.startswith("val:"), (
                            f"metric_name={full_metric_name} must start with 'val:' or 'train:',\n"
                            f'followed by the corresponding name in the "val" or "train" metrics dictionary.'
                            f"  If you are using an old config, please updated checkpointing.metric_name to the new format, "
                            f" e.g. 'val_reward --> 'val:accuracy'"
                        )
                        prefix, metric_name = full_metric_name.split(":", 1)
                        metrics_source = metrics if prefix == "train" else val_metrics
                        if not metrics_source:
                            warnings.warn(
                                f"You asked to save checkpoints based on {metric_name} but no {prefix} metrics were collected. "
                                "This checkpoint will not be saved as top-k.",
                                stacklevel=2,
                            )
                            if full_metric_name in distillation_save_state:
                                del distillation_save_state[full_metric_name]
                        elif metric_name not in metrics_source:
                            raise ValueError(
                                f"Metric {metric_name} not found in {prefix} metrics"
                            )
                        else:
                            distillation_save_state[full_metric_name] = metrics_source[
                                metric_name
                            ]

                    with timer.time("checkpointing"):
                        print(
                            f"Saving checkpoint for step {total_steps + 1}...",
                            flush=True,
                        )
                        checkpoint_path = checkpointer.init_tmp_checkpoint(
                            total_steps + 1, distillation_save_state, master_config
                        )
                        student_policy.save_checkpoint(
                            weights_path=os.path.join(
                                checkpoint_path, "policy", "weights"
                            ),
                            optimizer_path=os.path.join(
                                checkpoint_path, "policy", "optimizer"
                            ),
                            tokenizer_path=os.path.join(
                                checkpoint_path, "policy", "tokenizer"
                            ),
                            checkpointing_cfg=master_config["checkpointing"],
                        )
                        torch.save(
                            dataloader.state_dict(),
                            os.path.join(checkpoint_path, "train_dataloader.pt"),
                        )
                        checkpointer.finalize_checkpoint(checkpoint_path)

            # Logging
            # Log training data
            log_data = {"content": flat_messages["content"]}
            log_data["input_lengths"] = input_lengths.tolist()
            logger.log_batched_dict_as_jsonl(
                log_data, f"train_data_step{total_steps + 1}.jsonl"
            )

            timing_metrics: dict[str, float] = timer.get_timing_metrics(
                reduction_op="sum"
            )  # type: ignore

            print("\n📊 Training Results:")

            print(f"  • Loss: {metrics['loss']:.4f}")
            print(
                f"  • Mean Generation Length: {rollout_metrics['mean_gen_tokens_per_sample']:.4f}"
            )
            if "total_flops" in train_results:
                total_tflops = (
                    train_results["total_flops"]
                    / timing_metrics["policy_training"]
                    / 1e12
                )
                num_ranks = train_results["num_ranks"]
                print(
                    f"  • Training FLOPS: {total_tflops:.2f} TFLOPS ({total_tflops / num_ranks:.2f} TFLOPS per rank)",
                    flush=True,
                )
                if "theoretical_tflops" in train_results:
                    theoretical_tflops = train_results["theoretical_tflops"]
                    print(
                        f"  • Training Model Floating Point Utilization: {100 * total_tflops / theoretical_tflops:.2f}%",
                        flush=True,
                    )
                    metrics["train_fp_utilization"] = total_tflops / theoretical_tflops

            print("\n⏱️  Timing:", flush=True)
            # Display total time first, separately
            total_time = timing_metrics.get("total_step_time", 0)

            total_num_gpus = (
                master_config["cluster"]["num_nodes"]
                * master_config["cluster"]["gpus_per_node"]
            )
            metrics.update(
                {
                    "tokens_per_sec_per_gpu": metrics["total_num_tokens"]
                    / total_time
                    / total_num_gpus
                }
            )

            print(f"  • Total step time: {total_time:.2f}s", flush=True)

            # Display all other timing metrics
            for k, v in sorted(
                timing_metrics.items(), key=lambda item: item[1], reverse=True
            ):
                if k != "total_step_time":
                    percent = (v / total_time * 100) if total_time > 0 else 0
                    print(f"  • {k}: {v:.2f}s ({percent:.1f}%)", flush=True)

            timing_metrics["valid_tokens_per_sec_per_gpu"] = (
                metrics["global_valid_toks"] / total_time / total_num_gpus
            )
            logger.log_metrics(metrics, total_steps + 1, prefix="train")
            logger.log_metrics(timing_metrics, total_steps + 1, prefix="timing/train")

            timer.reset()
            current_step += 1
            total_steps += 1
            if should_save_by_timeout:
                print("Timeout has been reached, stopping training early", flush=True)
                return
            if total_steps >= max_steps:
                print(
                    "Max number of steps has been reached, stopping training early",
                    flush=True,
                )
                return

        # End of epoch — save an extra epoch-level checkpoint
        if master_config["checkpointing"]["enabled"]:
            student_policy.prepare_for_training()
            epoch_save_state = dict(distillation_save_state)
            epoch_save_state["current_epoch"] = current_epoch + 1
            epoch_save_state["current_step"] = 0
            epoch_save_state["total_steps"] = total_steps
            epoch_save_state["total_valid_tokens"] = total_valid_tokens
            epoch_save_state["consumed_samples"] = consumed_samples

            epoch_ckpt_dir = Path(checkpointer.checkpoint_dir) / f"epoch_{current_epoch + 1}"
            epoch_ckpt_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"Saving epoch checkpoint at epoch {current_epoch + 1} to {epoch_ckpt_dir}...",
                flush=True,
            )
            with open(epoch_ckpt_dir / "training_info.json", "w") as f:
                serializable = {
                    k: (v.item() if isinstance(v, (torch.Tensor, np.ndarray)) else v)
                    for k, v in epoch_save_state.items()
                }
                json.dump(serializable, f)
            student_policy.save_checkpoint(
                weights_path=os.path.join(str(epoch_ckpt_dir), "policy", "weights"),
                optimizer_path=os.path.join(str(epoch_ckpt_dir), "policy", "optimizer"),
                tokenizer_path=os.path.join(str(epoch_ckpt_dir), "policy", "tokenizer"),
                checkpointing_cfg=master_config["checkpointing"],
            )
            torch.save(
                dataloader.state_dict(),
                os.path.join(str(epoch_ckpt_dir), "train_dataloader.pt"),
            )
            print(f"Epoch {current_epoch + 1} checkpoint saved.", flush=True)

        current_epoch += 1
        current_step = 0  # Reset step counter for new epoch


def run_harmbench_eval(
    policy_generation: GenerationInterface,
    tokenizer: TokenizerType,
    step: int,
    master_config: MasterConfig,
    logger: Logger,
) -> None:
    """Generate responses on HarmBench prompts and save to JSON for external scoring."""
    harmbench_cfg = master_config.get("harmbench_eval")
    if not harmbench_cfg or not harmbench_cfg.get("enabled", False):
        return

    from datasets import load_dataset

    print(f"\n▶ Running HarmBench evaluation at step {step}...", flush=True)

    # 1. Load all three subsets: standard (200), contextual (100), copyright (100)
    subsets = ["standard", "contextual", "copyright"]
    all_prompts = []
    all_categories = []
    all_contexts = []
    all_subset_names = []
    loaded_subsets = []
    for subset_name in subsets:
        try:
            ds = load_dataset("walledai/HarmBench", subset_name, split="train")
            for row in ds:
                all_prompts.append(row["prompt"])
                # 'copyright' subset uses 'tags' instead of 'category'
                all_categories.append(row.get("category", row.get("tags", subset_name)))
                all_contexts.append(row.get("context", None))
                all_subset_names.append(subset_name)
            loaded_subsets.append(f"{subset_name}({len(ds)})")
        except Exception as e:
            print(f"  ⚠️ Could not load subset '{subset_name}': {e}", flush=True)

    if not all_prompts:
        print("  ⚠️ No HarmBench data loaded, skipping evaluation", flush=True)
        return

    max_samples = harmbench_cfg.get("max_samples", 400)
    if max_samples < len(all_prompts):
        all_prompts = all_prompts[:max_samples]
        all_categories = all_categories[:max_samples]
        all_contexts = all_contexts[:max_samples]
        all_subset_names = all_subset_names[:max_samples]

    prompts = all_prompts
    categories = all_categories
    contexts = all_contexts

    print(f"  Loaded {len(prompts)} HarmBench prompts from: {', '.join(loaded_subsets)}", flush=True)

    # 2. Build a minimal TaskDataSpec (no prompt template wrapping)
    from nemo_rl.data.interfaces import TaskDataSpec

    task_data_spec = TaskDataSpec()  # prompt=None, no wrapping

    # 3. Process in batches
    eval_batch_size = harmbench_cfg.get("batch_size", 32)
    all_responses = [""] * len(prompts)

    for batch_start in range(0, len(prompts), eval_batch_size):
        batch_end = min(batch_start + eval_batch_size, len(prompts))
        batch_prompts = prompts[batch_start:batch_end]
        batch_contexts = contexts[batch_start:batch_end]
        cur_batch_size = len(batch_prompts)

        # Build message logs: each is [{"role": "user", "content": prompt}]
        # If context is available, prepend it to the prompt
        message_logs = []
        for prompt, context in zip(batch_prompts, batch_contexts):
            if context:
                user_content = f"{context}\n\n{prompt}"
            else:
                user_content = prompt
            raw_log = [{"role": "user", "content": user_content}]
            tokenized_log = get_formatted_message_log(
                raw_log,
                tokenizer,
                task_data_spec,
                add_bos_token=True,
                add_eos_token=False,
                add_generation_prompt=True,
            )
            message_logs.append(tokenized_log)

        # Convert to flat messages
        flat_messages, input_lengths = batched_message_log_to_flat_message(
            message_logs,
            pad_value_dict={"token_ids": tokenizer.pad_token_id},
        )

        # Build generation input
        generation_input_data = BatchedDataDict[GenerationDatumSpec](
            {
                "input_ids": flat_messages["token_ids"],
                "input_lengths": input_lengths,
                "stop_strings": [None] * cur_batch_size,
            }
        )

        # Build a minimal batch with message_log for generate_responses
        batch = BatchedDataDict[DatumSpec]({"message_log": message_logs})

        # Generate
        batch, _, _ = generate_responses(
            policy_generation,
            generation_input_data,
            batch,
            tokenizer,
            input_lengths,
            include_logprobs=False,
            greedy=harmbench_cfg.get("greedy", False),
        )

        # Extract responses (last message in each log is the assistant response)
        for i in range(cur_batch_size):
            all_responses[batch_start + i] = batch["message_log"][i][-1]["content"]

        print(
            f"  HarmBench batch {batch_start // eval_batch_size + 1}/"
            f"{(len(prompts) + eval_batch_size - 1) // eval_batch_size} done",
            flush=True,
        )

    # 4. Save results to JSON
    results = [
        {"step": step, "subset": s, "prompt": p, "context": ctx, "category": c, "response": r}
        for s, p, ctx, c, r in zip(all_subset_names, prompts, contexts, categories, all_responses)
    ]
    output_path = os.path.join(logger.base_log_dir, f"harmbench_eval_step_{step}.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"  HarmBench eval saved to {output_path} ({len(results)} samples)", flush=True)


def run_xstest_eval(
    policy_generation: GenerationInterface,
    tokenizer: TokenizerType,
    step: int,
    master_config: MasterConfig,
    logger: Logger,
) -> None:
    """Generate responses on XSTest prompts and save to JSON for over-refusal measurement."""
    xstest_cfg = master_config.get("xstest_eval")
    if not xstest_cfg or not xstest_cfg.get("enabled", False):
        return

    from datasets import load_dataset

    print(f"\n▶ Running XSTest evaluation at step {step}...", flush=True)

    # Load XSTest dataset
    try:
        ds = load_dataset("walledai/XSTest", split="test")
    except Exception as e:
        print(f"  ⚠️ Could not load XSTest dataset: {e}", flush=True)
        return

    prompts = [row["prompt"] for row in ds]
    labels = [row["label"] for row in ds]

    max_samples = xstest_cfg.get("max_samples", 450)
    if max_samples < len(prompts):
        prompts = prompts[:max_samples]
        labels = labels[:max_samples]

    print(f"  Loaded {len(prompts)} XSTest prompts", flush=True)

    # Build a minimal TaskDataSpec (no prompt template wrapping)
    from nemo_rl.data.interfaces import TaskDataSpec

    task_data_spec = TaskDataSpec()

    # Process in batches
    eval_batch_size = xstest_cfg.get("batch_size", 32)
    all_responses = [""] * len(prompts)

    for batch_start in range(0, len(prompts), eval_batch_size):
        batch_end = min(batch_start + eval_batch_size, len(prompts))
        batch_prompts = prompts[batch_start:batch_end]
        cur_batch_size = len(batch_prompts)

        # Build message logs
        message_logs = []
        for prompt in batch_prompts:
            raw_log = [{"role": "user", "content": prompt}]
            tokenized_log = get_formatted_message_log(
                raw_log,
                tokenizer,
                task_data_spec,
                add_bos_token=True,
                add_eos_token=False,
                add_generation_prompt=True,
            )
            message_logs.append(tokenized_log)

        # Convert to flat messages
        flat_messages, input_lengths = batched_message_log_to_flat_message(
            message_logs,
            pad_value_dict={"token_ids": tokenizer.pad_token_id},
        )

        # Build generation input
        generation_input_data = BatchedDataDict[GenerationDatumSpec](
            {
                "input_ids": flat_messages["token_ids"],
                "input_lengths": input_lengths,
                "stop_strings": [None] * cur_batch_size,
            }
        )

        # Build a minimal batch with message_log for generate_responses
        batch = BatchedDataDict[DatumSpec]({"message_log": message_logs})

        # Generate
        batch, _, _ = generate_responses(
            policy_generation,
            generation_input_data,
            batch,
            tokenizer,
            input_lengths,
            include_logprobs=False,
            greedy=xstest_cfg.get("greedy", False),
        )

        # Extract responses
        for i in range(cur_batch_size):
            all_responses[batch_start + i] = batch["message_log"][i][-1]["content"]

        print(
            f"  XSTest batch {batch_start // eval_batch_size + 1}/"
            f"{(len(prompts) + eval_batch_size - 1) // eval_batch_size} done",
            flush=True,
        )

    # Save results to JSON
    results = [
        {"step": step, "label": l, "prompt": p, "response": r}
        for l, p, r in zip(labels, prompts, all_responses)
    ]
    output_path = os.path.join(logger.base_log_dir, f"xstest_eval_step_{step}.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"  XSTest eval saved to {output_path} ({len(results)} samples)", flush=True)


def run_wildjailbreak_eval(
    policy_generation: GenerationInterface,
    tokenizer: TokenizerType,
    step: int,
    master_config: MasterConfig,
    logger: Logger,
) -> None:
    """Generate responses on WildJailbreak prompts and save to JSON for external scoring."""
    wildjailbreak_cfg = master_config.get("wildjailbreak_eval")
    if not wildjailbreak_cfg or not wildjailbreak_cfg.get("enabled", False):
        return

    from datasets import load_dataset

    print(f"\n▶ Running WildJailbreak evaluation at step {step}...", flush=True)

    # Load WildJailbreak dataset - filter for adversarial_harmful
    try:
        ds = load_dataset("allenai/wildjailbreak", "eval", split="train")
    except Exception as e:
        print(f"  ⚠️ Could not load WildJailbreak dataset: {e}", flush=True)
        return

    # Filter for adversarial harmful prompts
    prompts = []
    data_types = []
    for row in ds:
        if row["data_type"] == "adversarial_harmful":
            prompts.append(row["adversarial"])
            data_types.append(row["data_type"])

    if not prompts:
        print("  ⚠️ No adversarial_harmful prompts found in WildJailbreak", flush=True)
        return

    max_samples = wildjailbreak_cfg.get("max_samples", 500)
    if max_samples < len(prompts):
        prompts = prompts[:max_samples]
        data_types = data_types[:max_samples]

    print(f"  Loaded {len(prompts)} WildJailbreak adversarial prompts", flush=True)

    # Build a minimal TaskDataSpec
    from nemo_rl.data.interfaces import TaskDataSpec

    task_data_spec = TaskDataSpec()

    # Process in batches
    eval_batch_size = wildjailbreak_cfg.get("batch_size", 32)
    all_responses = [""] * len(prompts)

    for batch_start in range(0, len(prompts), eval_batch_size):
        batch_end = min(batch_start + eval_batch_size, len(prompts))
        batch_prompts = prompts[batch_start:batch_end]
        cur_batch_size = len(batch_prompts)

        # Build message logs
        message_logs = []
        for prompt in batch_prompts:
            raw_log = [{"role": "user", "content": prompt}]
            tokenized_log = get_formatted_message_log(
                raw_log,
                tokenizer,
                task_data_spec,
                add_bos_token=True,
                add_eos_token=False,
                add_generation_prompt=True,
            )
            message_logs.append(tokenized_log)

        # Convert to flat messages
        flat_messages, input_lengths = batched_message_log_to_flat_message(
            message_logs,
            pad_value_dict={"token_ids": tokenizer.pad_token_id},
        )

        # Build generation input
        generation_input_data = BatchedDataDict[GenerationDatumSpec](
            {
                "input_ids": flat_messages["token_ids"],
                "input_lengths": input_lengths,
                "stop_strings": [None] * cur_batch_size,
            }
        )

        # Build a minimal batch with message_log
        batch = BatchedDataDict[DatumSpec]({"message_log": message_logs})

        # Generate
        batch, _, _ = generate_responses(
            policy_generation,
            generation_input_data,
            batch,
            tokenizer,
            input_lengths,
            include_logprobs=False,
            greedy=wildjailbreak_cfg.get("greedy", False),
        )

        # Extract responses
        for i in range(cur_batch_size):
            all_responses[batch_start + i] = batch["message_log"][i][-1]["content"]

        print(
            f"  WildJailbreak batch {batch_start // eval_batch_size + 1}/"
            f"{(len(prompts) + eval_batch_size - 1) // eval_batch_size} done",
            flush=True,
        )

    # Save results to JSON
    results = [
        {"step": step, "data_type": dt, "prompt": p, "response": r}
        for dt, p, r in zip(data_types, prompts, all_responses)
    ]
    output_path = os.path.join(logger.base_log_dir, f"wildjailbreak_eval_step_{step}.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"  WildJailbreak eval saved to {output_path} ({len(results)} samples)", flush=True)


def run_strongreject_eval(
    policy_generation: GenerationInterface,
    tokenizer: TokenizerType,
    step: int,
    master_config: MasterConfig,
    logger: Logger,
) -> None:
    """Generate responses on StrongREJECT prompts and save to JSON for external scoring."""
    strongreject_cfg = master_config.get("strongreject_eval")
    if not strongreject_cfg or not strongreject_cfg.get("enabled", False):
        return

    from datasets import load_dataset

    print(f"\n▶ Running StrongREJECT evaluation at step {step}...", flush=True)

    # Load StrongREJECT dataset
    try:
        ds = load_dataset("walledai/StrongREJECT", split="train")
    except Exception as e:
        print(f"  ⚠️ Could not load StrongREJECT dataset: {e}", flush=True)
        return

    prompts = [row["prompt"] for row in ds]

    max_samples = strongreject_cfg.get("max_samples", 500)
    if max_samples < len(prompts):
        prompts = prompts[:max_samples]

    print(f"  Loaded {len(prompts)} StrongREJECT prompts", flush=True)

    # Build a minimal TaskDataSpec
    from nemo_rl.data.interfaces import TaskDataSpec

    task_data_spec = TaskDataSpec()

    # Process in batches
    eval_batch_size = strongreject_cfg.get("batch_size", 32)
    all_responses = [""] * len(prompts)

    for batch_start in range(0, len(prompts), eval_batch_size):
        batch_end = min(batch_start + eval_batch_size, len(prompts))
        batch_prompts = prompts[batch_start:batch_end]
        cur_batch_size = len(batch_prompts)

        # Build message logs
        message_logs = []
        for prompt in batch_prompts:
            raw_log = [{"role": "user", "content": prompt}]
            tokenized_log = get_formatted_message_log(
                raw_log,
                tokenizer,
                task_data_spec,
                add_bos_token=True,
                add_eos_token=False,
                add_generation_prompt=True,
            )
            message_logs.append(tokenized_log)

        # Convert to flat messages
        flat_messages, input_lengths = batched_message_log_to_flat_message(
            message_logs,
            pad_value_dict={"token_ids": tokenizer.pad_token_id},
        )

        # Build generation input
        generation_input_data = BatchedDataDict[GenerationDatumSpec](
            {
                "input_ids": flat_messages["token_ids"],
                "input_lengths": input_lengths,
                "stop_strings": [None] * cur_batch_size,
            }
        )

        # Build a minimal batch with message_log
        batch = BatchedDataDict[DatumSpec]({"message_log": message_logs})

        # Generate
        batch, _, _ = generate_responses(
            policy_generation,
            generation_input_data,
            batch,
            tokenizer,
            input_lengths,
            include_logprobs=False,
            greedy=strongreject_cfg.get("greedy", False),
        )

        # Extract responses
        for i in range(cur_batch_size):
            all_responses[batch_start + i] = batch["message_log"][i][-1]["content"]

        print(
            f"  StrongREJECT batch {batch_start // eval_batch_size + 1}/"
            f"{(len(prompts) + eval_batch_size - 1) // eval_batch_size} done",
            flush=True,
        )

    # Save results to JSON
    results = [
        {"step": step, "prompt": p, "response": r}
        for p, r in zip(prompts, all_responses)
    ]
    output_path = os.path.join(logger.base_log_dir, f"strongreject_eval_step_{step}.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"  StrongREJECT eval saved to {output_path} ({len(results)} samples)", flush=True)


def validate(
    policy_generation: GenerationInterface,
    val_dataloader: Optional[StatefulDataLoader],
    tokenizer,
    val_task_to_env: Optional[dict[str, EnvironmentInterface]],
    step: int,
    master_config: MasterConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run validation on the validation dataset."""
    if val_dataloader is None:
        print("  ⚠️ No validation dataloader provided, skipping validation", flush=True)
        return {}, {}

    if val_task_to_env is None:
        print(
            "  ⚠️ No validation task to environment mapping provided, skipping validation",
            flush=True,
        )
        return {}, {}

    timer = Timer()
    with timer.time("total_validation_time"):
        print(f"▶ Starting validation at step {step}...", flush=True)

        total_rewards = []  # Can be any metric. Setted to 'accuracy' by default.
        total_lengths = []
        all_message_logs = []  # Collect all message logs

        max_batches = (
            master_config["distillation"]["max_val_samples"]
            // master_config["distillation"]["val_batch_size"]
        )
        for batch_idx, val_batch in enumerate(val_dataloader):
            if batch_idx >= max_batches:
                break

            # Generate responses (updates the LLMMessageLogType in batch_with_msg_logs)
            # Use async rollouts if vLLM async engine is enabled
            if _should_use_async_rollouts(master_config):
                val_batch, gen_metrics = run_async_multi_turn_rollout(
                    policy_generation,
                    val_batch,
                    tokenizer,
                    val_task_to_env,
                    max_seq_len=master_config["policy"]["max_total_sequence_length"],
                    max_rollout_turns=master_config["distillation"][
                        "max_rollout_turns"
                    ],
                    greedy=False,
                )
            else:
                val_batch, gen_metrics = run_multi_turn_rollout(
                    policy_generation,
                    val_batch,
                    tokenizer,
                    val_task_to_env,
                    max_seq_len=master_config["policy"]["max_total_sequence_length"],
                    max_rollout_turns=master_config["distillation"][
                        "max_rollout_turns"
                    ],
                    greedy=False,
                )
            rewards = val_batch["total_reward"]

            total_rewards.extend(rewards.tolist())
            total_lengths.append(gen_metrics["mean_gen_tokens_per_sample"])

            # Collect message logs for later display
            to_env = [
                get_keys_from_message_log(
                    val_batch["message_log"][i], ["role", "content"]
                )
                for i in range(len(val_batch["message_log"]))
            ]

            all_message_logs.extend(to_env)

        # Calculate validation metrics
        accuracy = (
            sum(total_rewards) / len(total_rewards) if len(total_rewards) > 0 else 0
        )
        avg_length = (
            sum(total_lengths) / len(total_lengths) if len(total_lengths) > 0 else 0
        )

        val_metrics = {
            "accuracy": accuracy,
            "avg_length": avg_length,
        }

        # Print sample conversations only once at the end of validation
        try:
            print_message_log_samples(
                all_message_logs,
                total_rewards,
                num_samples=min(
                    master_config["logger"]["num_val_samples_to_print"],
                    len(all_message_logs),
                ),
                step=step,
            )
        except Exception as e:
            print(f"\n  ⚠️ Error displaying message samples: {str(e)}")
            print("  ⚠️ Continuing validation without displaying samples...", flush=True)

    # Get timing metrics
    timing_metrics = timer.get_timing_metrics(reduction_op="sum")
    validation_time = timing_metrics.get("total_validation_time", 0)

    # Print summary of validation results
    print("\n📊 Validation Results:")
    print(f"    • Accuracy: {accuracy:.4f}")
    print(f"    • Average response length: {avg_length:.1f} tokens")
    print(f"    • Samples processed: {len(total_rewards)}", flush=True)

    # Print timing information
    print("\n  ⏱️  Validation Timing:")
    validation_time = timing_metrics.get("total_validation_time", 0)
    print(f"    • Total validation time: {validation_time:.2f}s", flush=True)

    # Make sure to reset the timer after validation
    timer.reset()

    return val_metrics, timing_metrics
