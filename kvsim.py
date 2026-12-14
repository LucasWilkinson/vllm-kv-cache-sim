"""Weight-free vLLM V1 worker for text generation load tests."""

import math
import time

import torch

from vllm.v1.core import block_pool
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    ManagerConfig,
    MambaSpec,
    MLAAttentionSpec,
    MambaAttentionBackendEnum,
    SparseCacheRole,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase


def q38_layers(block):
    """Per-rank Qwen3.8-Flash-Next TP4 layout from the replay capture."""
    layers = {}

    def add(name, count, manager, spec, **params):
        cfg = ManagerConfig(manager, manager.Params(**params))
        for i in range(count):
            layers[f"model.layers.{i}.{name}"] = KVCacheLayerConfig(cfg, spec)

    state = dict(
        block_size=block, page_size_padded=block * 1024 if block == 832 else None
    )
    policy = dict(
        enable_prefix_caching=True,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=block,
    )
    add(
        "linear_attn",
        36,
        MambaManager,
        MambaSpec(
            **state,
            shapes=((3, 2560), (12, 128, 128)),
            dtypes=(torch.bfloat16, torch.float32),
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        ),
        **policy,
    )
    add(
        "ple",
        1,
        MambaManager,
        MambaSpec(
            **state,
            shapes=((9, 10240),),
            dtypes=(torch.bfloat16,),
            tp_replicated=True,
            mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
        ),
        **policy,
    )
    common = dict(dtype=torch.bfloat16, num_kv_heads=1, dcp_sharded=True)
    add(
        "ring",
        12,
        CircularBufferManager,
        AttentionSpec(**common, block_size=4, head_size=140, head_size_v=0),
    )
    add(
        "index",
        12,
        FullAttentionManager,
        MLAAttentionSpec(
            **common,
            block_size=block,
            head_size=128,
            head_size_v=0,
            tokens_per_state=4,
            cache_role=SparseCacheRole.INDEXER,
        ),
    )
    add(
        "attn",
        12,
        FullAttentionManager,
        AttentionSpec(
            **common,
            block_size=block,
            head_size=256,
            head_size_v=256,
            cache_role=SparseCacheRole.SPARSE,
            topk_buffer_width=2051,
            is_index_group_leader=True,
        ),
    )
    return layers


class MockWorker(WorkerBase):
    def init_device(self):
        self.device = torch.device("cpu")
        self.prefill = {}
        opts = self.vllm_config.additional_config
        self.profile = opts.get("profile", "dense")
        self.token = int(opts.get("token_id", 374))
        self.delay = float(opts.get("step_ms", 0)) / 1000

        if not 0 <= self.token < self.model_config.get_vocab_size():
            raise ValueError("token_id outside model vocabulary")
        if not math.isfinite(self.delay) or self.delay < 0:
            raise ValueError("step_ms must be finite and non-negative")
        pc = self.parallel_config
        if (
            pc.world_size != pc.tensor_parallel_size
            or pc.decode_context_parallel_size != 1
            or pc.data_parallel_size != 1
        ):
            raise ValueError("MockWorker supports tensor parallelism only")
        if self.speculative_config or self.kv_transfer_config or self.lora_config:
            raise ValueError("Disable speculative decoding, KV transfer and LoRA")

    def load_model(self, **kwargs):
        pass

    def get_supported_tasks(self):
        return ("generate",)

    def get_supported_kv_cache_layouts(self):
        return ["BLHNC"]

    def determine_available_memory(self):
        budget = self.cache_config.kv_cache_memory_bytes
        if not budget:
            raise ValueError("Set --kv-cache-memory-bytes per simulated rank")
        return budget

    def get_kv_cache_layer_configs(self):
        block = self.cache_config.block_size
        pc = self.parallel_config
        model = self.model_config
        if self.profile == "q38":
            expected = 64 if hasattr(block_pool, "SlabPool") else 832
            if (
                pc.tensor_parallel_size != 4
                or block != expected
                or not self.cache_config.enable_prefix_caching
            ):
                raise ValueError(
                    f"q38 requires TP4, prefix caching and --block-size {expected}"
                )
            return q38_layers(block)
        if (
            self.profile != "dense"
            or model.is_hybrid
            or model.is_deepseek_mla
            or model.get_sliding_window() is not None
            or self.cache_config.cache_dtype != "auto"
        ):
            raise ValueError(
                "Use a full-attention model with auto KV dtype or profile q38"
            )
        spec = AttentionSpec(
            block_size=block,
            num_kv_heads=model.get_num_kv_heads(pc),
            head_size=model.get_head_size(),
            dtype=model.dtype,
        )
        manager = ManagerConfig(FullAttentionManager, FullAttentionManager.Params())
        return {
            f"model.layers.{i}.attn": KVCacheLayerConfig(manager, spec)
            for i in range(model.get_num_layers(pc))
        }

    def initialize_from_config(self, kv_cache_config):
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks

    def compile_or_warm_up_model(self):
        return CompilationTimes(0, 0)

    def execute_model(self, scheduler_output):
        batch = scheduler_output
        for rid in batch.finished_req_ids:
            self.prefill.pop(rid, None)
        if not batch.total_num_scheduled_tokens:
            return ModelRunnerOutput(req_ids=[])
        cached = batch.scheduled_cached_reqs
        done = dict(zip(cached.req_ids, cached.num_computed_tokens))
        for req in batch.scheduled_new_reqs:
            self.prefill[req.req_id] = len(req.prefill_token_ids)
            done[req.req_id] = req.num_computed_tokens
        ids = list(batch.num_scheduled_tokens)
        tokens = [
            [self.token]
            if done[rid] + batch.num_scheduled_tokens[rid] >= self.prefill[rid]
            else []
            for rid in ids
        ]
        if self.delay:
            time.sleep(self.delay)
        self.output = ModelRunnerOutput(req_ids=ids, sampled_token_ids=tokens)

    def sample_tokens(self, grammar_output):
        output, self.output = self.output, None
        return output
