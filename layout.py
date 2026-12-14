"""Rebuild the scheduler-visible portion of a fixed KV cache layout."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.v1.core import block_pool, single_type_kv_cache_manager as managers
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
    ManagerConfig,
)
from vllm.v1.structured_output import StructuredOutputManager

SLABS = hasattr(block_pool, "SlabPool")
PROFILE = "slabs" if SLABS else "blocks"
LAYOUTS = json.loads((Path(__file__).parent / "profiles" / "layouts.json").read_text())


def groups(layout):
    result = []
    for group in layout["groups"]:
        manager = getattr(managers, group["manager"] + "Manager")
        policy = ManagerConfig(manager, manager.Params(**group.get("params", {})))
        block = group["block"]
        # The scheduler uses manager policies. No worker tensors are allocated.
        if manager is managers.MambaManager:
            spec = MambaSpec(
                block_size=block, shapes=((1, 1),), dtypes=(torch.float32,)
            )
        else:
            spec = AttentionSpec(
                block_size=block,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
                dcp_sharded=group.get("dcp_sharded", False),
            )
        packing = {"blocks_per_slab": group.get("packing", 1)} if SLABS else {}
        for _ in range(group.get("repeat", 1)):
            result.append(
                KVCacheGroup(
                    kv_cache_specs={f"layer{len(result)}": spec},
                    manager_config=policy,
                    block_size=block,
                    dcp_sharded=spec.dcp_sharded,
                    **packing,
                )
            )
    return result


def build(args):
    layout = LAYOUTS[args.layout]
    if SLABS:
        layout = layout | layout["slabs"]
    budget = args.cache_bytes or layout["budget_bytes"]
    units = budget // layout["unit_bytes"]
    if units < 2:
        raise ValueError(
            "Cache budget must fit a null unit and at least one usable unit"
        )
    cache = KVCacheConfig(
        num_blocks=units,
        kv_cache_tensors=[],
        kv_cache_groups=groups(layout),
        prefix_cache_retention_interval=None if args.dense else 0,
    )
    if args.shared:
        if not SLABS:
            raise ValueError("--shared requires a slab checkout")
        cache.slab_sharing_preference = "shared"
    # ModelConfig reads local metadata only. The cache layout comes from the profile.
    with TemporaryDirectory() as directory:
        config = dict(
            model_type="qwen3",
            architectures=["Qwen3ForCausalLM"],
            max_position_embeddings=args.context,
            hidden_size=1024,
            num_attention_heads=16,
            num_key_value_heads=8,
            num_hidden_layers=28,
            head_dim=128,
            vocab_size=151936,
        )
        (Path(directory) / "config.json").write_text(json.dumps(config))
        model = ModelConfig(
            model=directory,
            dtype="bfloat16",
            skip_tokenizer_init=True,
            max_model_len=args.context,
            seed=123,
        )
        v = VllmConfig(
            model_config=model,
            cache_config=CacheConfig(block_size=64, enable_prefix_caching=True),
            scheduler_config=SchedulerConfig(
                max_num_seqs=args.concurrency,
                max_model_len=args.context,
                max_num_batched_tokens=args.batch_tokens,
                enable_chunked_prefill=True,
                async_scheduling=False,
                is_encoder_decoder=False,
                watermark=0.0,
            ),
        )
        v.cache_config.num_gpu_blocks = units
        v.cache_config.block_size = v.cache_config.mamba_block_size = layout["block"]
        return Scheduler(
            vllm_config=v,
            kv_cache_config=cache,
            block_size=layout["block"],
            hash_block_size=layout["hash"],
            collect_stats=True,
            structured_output_manager=StructuredOutputManager(v),
        )
