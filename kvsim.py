"""Weight-free vLLM V1 worker for text generation load tests."""

import math
import time

import torch

from vllm.config import set_current_vllm_config
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.cpu.attn_utils import get_kv_cache_layer_configs
from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase


class MockWorker(WorkerBase):
    def init_device(self):
        self.device = torch.device("cpu")
        self.prefill = {}
        opts = self.vllm_config.additional_config
        if "profile" in opts:
            raise ValueError("Remove profile and pass the target model to vllm serve")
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

        with set_current_vllm_config(self.vllm_config):
            init_worker_distributed_environment(
                self.vllm_config,
                self.rank,
                self.distributed_init_method,
                self.local_rank,
                backend="gloo",
            )

    def load_model(self, **kwargs):
        with set_default_torch_dtype(self.model_config.dtype), torch.device("meta"):
            self.model = initialize_model(self.vllm_config)

    def get_model(self):
        return self.model

    def get_supported_tasks(self):
        return ("generate",)

    def determine_available_memory(self):
        budget = self.cache_config.kv_cache_memory_bytes
        if not budget:
            raise ValueError("Set --kv-cache-memory-bytes per simulated rank")
        return budget

    def get_kv_cache_layer_configs(self):
        return get_kv_cache_layer_configs(self.vllm_config)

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
