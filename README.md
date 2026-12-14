# vLLM KV cache simulator

Replay prompts and predetermined replies on the **real synchronous vLLM scheduler**.
One Python process imports the checkout you choose, calls `Scheduler.schedule()`,
supplies a `ModelRunnerOutput` and calls `update_from_output()`. This exercises
admission, prefix lookup, allocation, eviction and preemption without model weights,
a server, a GPU or a plugin.

## Run a case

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
