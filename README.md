# vLLM KV cache simulator

Replay prompts and predetermined replies offline on the **real synchronous vLLM scheduler**.
One Python process imports the checkout you choose, calls `Scheduler.schedule()`,
supplies a `ModelRunnerOutput` and calls `update_from_output()`. This exercises
admission, prefix lookup, allocation, eviction and preemption without model weights,
a server, a GPU or a plugin.

## Serve with a mock worker

Use this path for HTTP workloads, real tokenization, worker IPC, admission,
prefix caching, streaming, and Prometheus metrics. The offline replay below
is better for exact token histories and deterministic scheduling.

Install into the environment of a working CPU vLLM checkout. The package
deliberately leaves the choice of vLLM revision to you. Tested on Linux with
Python 3.13.14, vLLM `eb8aff0a4b` and [PR 71224](https://github.com/vllm-project/vllm/pull/71224)
at `a38fc666c7`. The worker uses internal V1 interfaces.

```bash
# From the simulator repository with the vLLM environment active
uv pip install .
export VLLM_TARGET_DEVICE=cpu CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export VLLM_CPU_OMP_THREADS_BIND=nobind VLLM_WORKER_MULTIPROC_METHOD=spawn
unset VLLM_CPU_KVCACHE_SPACE
BLOCK=832  # use 64 on the slab PR
vllm serve Qwen/Qwen3-0.6B --served-model-name kvsim --host 127.0.0.1 \
  --distributed-executor-backend mp --worker-cls kvsim.MockWorker \
  --tensor-parallel-size 4 --block-size "$BLOCK" --enable-prefix-caching \
  --kv-cache-memory-bytes 107374182400 --max-model-len 8192 \
  --max-num-batched-tokens 2048 --max-num-seqs 16 \
  --enforce-eager --no-async-scheduling \
  --additional-config '{"profile":"q38","token_id":374,"step_ms":2}'
```

The Qwen3-0.6B model provides config, vocabulary and chat template. The
`q38` profile supplies the captured Qwen3.8-Flash-Next-FP8 TP4 cache
geometry to the checkout's planner. At 100 GiB per rank the reference
builds plan 9,884 blocks on main or 3,671 slabs on the PR. Four CPU worker
processes report this capacity without allocating the KV tensors or loading
weights. Use a local snapshot path in place of the model ID for offline runs.

For a smaller full-attention example use `--tensor-parallel-size 1`,
`--block-size 64`, `--kv-cache-memory-bytes 1073741824` and
`--additional-config '{"profile":"dense"}'`. This default profile derives
the layers, KV heads, head size and dtype from the serving model. It assumes
standard K/V tensors with equal head sizes and auto cache dtype.

In another terminal, check a repeated 5,000-token prompt and a streaming
chat response on an idle server. Run AIPerf in a separate environment.

```bash
uv run --no-project smoke.py
uvx --from aiperf==0.15.0 aiperf profile \
  --model kvsim --url http://127.0.0.1:8000 --endpoint-type chat \
  --tokenizer Qwen/Qwen3-0.6B --streaming --isl 256 --osl 16 \
  --concurrency 4 --request-count 16 --ui simple
curl -s http://127.0.0.1:8000/metrics | grep '^vllm:prefix_cache_'
```

Use `--num-prefix-prompts 2 --prefix-prompt-length 4096` for shared
prefixes. Change AIPerf concurrency independently of the scheduler's
`--max-num-seqs` cap. Restart the server for cold-cache comparisons.
Set an explicit output length. The worker repeats one ordinary token (374
decodes to " is" on the example tokenizer) until the server stops generation.
Choose a valid non-special token for other tokenizers. Identical synthetic
replies can distort reuse in multi-turn traffic.

`step_ms` adds a fixed delay per nonempty scheduler step on each worker,
defaulting to zero. The CPU backend runs synchronously. This measures the
serving stack under synthetic timing and omits GPU computation, collective
communication and real sampling. Don't interpret AIPerf throughput or latency
as hardware predictions. Use plain text generation without tools, reasoning
parsers, logprobs, constrained decoding, LoRA, speculative decoding or KV
transfer. Only single-node tensor parallelism is in scope.

### Validation against an H200

The zero-delay worker matched the H200's prefix hit rate exactly in the
fixed-order run and when the shared prefixes fit in cache. Under pressure,
the mock averaged **1.54 percentage points higher** across four runs,
including one repeat. The largest gap was **4.12 points**.

| Workload | H200 hit rate | Mock hit rate |
| --- | ---: | ---: |
| Fixed order, one outstanding request | 38.27% | 38.27% |
| Two shared prefixes, seed 145 | 75.72% | 75.72% |
| Twelve prefixes, seed 870 | 42.80% | 43.00% |
| Twelve prefixes, seed 871 | 38.68% | 42.80% |
| Twelve prefixes, seed 872 | 45.88% | 45.88% |
| Twelve prefixes, seed 871 repeated | 39.09% | 40.95% |

Both servers used the same vLLM source and Qwen3-0.6B at TP1 with synchronous
scheduling. The H200 ran the model in BF16. The CPU worker used
`profile=dense` and `step_ms=0`. Each server reported 73 blocks of 64 tokens
(4,672 tokens) with a 512 MiB KV budget. Each run sent 48 requests with
648 prompt tokens including formatting and 16 generated tokens per request.
Hit rate is cached prompt tokens divided by all 31,104 prompt tokens.

The five concurrent runs used AIPerf 0.15.0 with streaming chat, concurrency
4, 512-token shared prefixes and 128-token suffixes. The paired input files
had identical SHA-256 hashes. From first request start to last response,
the runs averaged **2.30 s on the H200 and 0.19 s on the mock** (about
12× faster replay). Faster responses can change request ordering and eviction
under contention, even with the same inputs.

Neither server preempted a request. This small test covers dense attention
only. Hybrid models such as Qwen3.8, slab allocation and preemption under load
still need hardware validation. [Download the per-run counts and timings](validation/qwen3-h200.csv).

## Run an offline case

Use a Python environment that can import your vLLM checkout and its dependencies.
The examples assume you are in this repo and have a neighboring vLLM checkout
with a working virtual environment. Tested on Linux with Python 3.13.14 and macOS with Python 3.14.6.

```bash
export VLLM_DIR="$PWD/../vllm"
export PYTHONPATH="$VLLM_DIR"
export PYTHONHASHSEED=37 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$VLLM_DIR/.venv/bin/python"
"$PY" replay.py --layout q35 --workload decode --out baseline.json
```

The result records the imported vLLM path, cache profile, prompt and output
counts, prefix hits, scheduled tokens, steps, preemptions and scheduler CPU time.
The signature hashes the scheduled request IDs, token counts and supplied outputs
at each step. Every completed request must match its expected reply and all
allocatable space must return to the pool at the end.

## Compare two checkouts

Use a fresh process for each checkout. These examples assume a second checkout
at `../vllm-slabs` with compatible dependencies. Set `PY` separately if needed.
The reference revisions are [main at eb8aff0a4b](https://github.com/vllm-project/vllm/commit/eb8aff0a4b31940066b8fab26c8a489dcdd1a571)
and [PR #71224 at a38fc666c7](https://github.com/vllm-project/vllm/commit/a38fc666c7cfd430d92878c26486097448844e94).

```bash
SLABS="$PWD/../vllm-slabs"
PYTHONPATH="$SLABS" "$PY" replay.py --layout q35 --workload decode --out candidate.json
"$PY" compare.py baseline.json candidate.json

# All 96 synthetic cases. Add --layout q35 to both runs for a smaller sweep.
PYTHONPATH="$VLLM_DIR" "$PY" suite.py --out main-short.json
PYTHONPATH="$SLABS" "$PY" suite.py --out pr-short.json
"$PY" compare.py main-short.json pr-short.json
```

Deltas are candidate minus baseline. An asterisk marks fewer hit tokens, more
scheduled tokens, more steps or more preemptions. The exit status is 0 for
a clean comparison, 1 for any regression and 2 for mismatched cases. CPU time
covers schedule and update calls on the current thread. It is informational.
A higher hit rate can coincide with more work if preemption forces recomputation.

The default case is a reproducible example. At the reference revisions, the
256-request Qwen3.5 decode case reuses 908,352 of 1,103,105 prompt tokens on
main and 526,848 on the slab branch. Both finish with zero preemptions.

## Replay AgentX

Download the [SemiAnalysis public trace](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126)
once (1.85 GB). Preparation verifies the file checksum and extracts the nine
cohorts used by the 84-case suite. Each contains 64 sessions of 16 turns.
The suite can take hours on a single CPU. Start with one case.

```bash
curl -fL -o traces.jsonl https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/resolve/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl
"$PY" prepare.py traces.jsonl

# Tight Kimi K3 with reply overlap. Keep the byte budget identical.
kimi() {
    "$PY" replay.py --trace traces/agent-4.jsonl --layout kimi3 \
        --cache-bytes 70708101120 --overlap "$@"
}
PYTHONPATH="$VLLM_DIR" kimi --out main.json
PYTHONPATH="$SLABS" kimi --out exclusive.json
PYTHONPATH="$SLABS" kimi --shared --out shared.json
"$PY" compare.py main.json exclusive.json
"$PY" compare.py exclusive.json shared.json

# Use --layout to run one of the six layouts, or omit it for all 84 cases.
PYTHONPATH="$VLLM_DIR" "$PY" suite.py --traces traces --layout q38 --out base-q38.json
PYTHONPATH="$SLABS" "$PY" suite.py --traces traces --layout q38 --out pr-q38.json
"$PY" compare.py base-q38.json pr-q38.json
```

Each session releases its next turn when the preceding turn finishes. The replay
uses this dependency order and ignores wall-clock timestamps. Each public block
hash expands into 64 synthetic token IDs. By default each reply uses a distinct
repeated token. With `--overlap`, consecutive turns that share the entire prompt
can use the following prompt's next tokens as the reply. This is an assumption
about reuse. Recorded reply IDs take precedence.

## Bring your own trace

Save one JSON object per line. Within a session, ordinals must increase. Supply
either `prompt_token_ids` or `blocks` (session-qualified integer hashes, 64 tokens
each). The optional `output_token_ids` must have length `output_tokens`.

```jsonl
{"session_id":"a","ordinal":0,"prompt_token_ids":[11,12,13],"output_tokens":2,"output_token_ids":[14,15]}
{"session_id":"a","ordinal":1,"prompt_token_ids":[11,12,13,14,15,16],"output_tokens":1}
```

```bash
"$PY" replay.py --trace my.jsonl --layout q3 --concurrency 4 --context 8192 --batch-tokens 8192
```

## What the layouts represent

The [layout profiles](profiles/layouts.json) apply the `slabs` overrides when
the imported allocator exposes `SlabPool`. They freeze scheduler-visible group
policies, block sizes, hash granularity, packing and byte costs from the reference
runs. `--cache-bytes` sets a common budget rounded down to whole allocation units.
One unit is reserved for null blocks. `--dense` enables dense retention and
`--shared` selects shared placement on slab builds.

The synthetic workloads are `repeat`, `parallel`, `short`, `split`, `branch`,
`decode`, `chatlong` and `many`. The layouts are `q3`, `q35`, `q38`, `glm`,
`kimi3`, `kimi31`, `gemma`, `ergo`, `inkling2`, `mla` and `dsa`. Kimi, Ergo and
Inkling are approximate layouts. The short suite also runs Gemma with dense retention.

The local Qwen metadata and one placeholder layer per cache group only initialize
scheduler structures. Changes to model planning require refreshed profiles.
The simulator exercises synchronous scheduling with prefix caching, chunked
prefill and zero watermark. GPU throughput, async scheduling, offloading and
generated-text quality require separate measurements. The vLLM imports are
internal APIs and can change across revisions.
