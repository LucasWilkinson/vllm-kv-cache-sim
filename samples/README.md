# Prefix cache reuse across six model layouts

[View the full chart](models.svg) · [Download results](expected.csv) · [Replay commands](#replay-commands)

![Prefix hit rates and changes from main across six model layouts on agent-6 and two more Qwen runs on agent-4](models.svg)

The top panel uses **the same 1,024 requests** across all six TP4 layouts.
The bottom panel shows two more Qwen regressions on a different sample.
We selected these samples to investigate Qwen losses in
[vLLM PR #71224](https://github.com/vllm-project/vllm/pull/71224).
They do not represent a full AgentX run.

The CPU replay runs the real synchronous scheduler with
[fixed cache layouts](../profiles/layouts.json). Kimi, Ergo and Inkling
layouts are approximate. The results measure cache reuse, not GPU throughput.
Each policy gets 100 GiB per rank. A dash means the model has no circular
buffer in this layout.

## Download the samples

Both files come with the clone. Each includes 64 sessions with 16 nonempty
requests per session. Turn numbers count from 1 after sorting by time,
including subagent calls and skipping empty inputs or outputs.

| Download | Turns per session | Prompt tokens | Concurrency | Session list |
|---|---|---:|---|---|
| [agent-6.jsonl.gz](https://raw.githubusercontent.com/LucasWilkinson/vllm-kv-cache-sim/main/samples/agent-6.jsonl.gz) | 17–32 | 96,868,864 | 8 | [Sample 6](../profiles/sessions.json#L8) |
| [agent-4.jsonl.gz](https://raw.githubusercontent.com/LucasWilkinson/vllm-kv-cache-sim/main/samples/agent-4.jsonl.gz) | 1–16 | 88,307,712 | 16 and 32 | [Sample 4](../profiles/sessions.json#L6) |

Compare policies within a row. Changing samples also changes the prompts.

## Replay commands

Run from the simulator root with a Python environment that can import both
vLLM revisions and their dependencies. We used Linux and Python 3.13.14.
Point the variables below at the [baseline](https://github.com/vllm-project/vllm/commit/eb8aff0a4b31940066b8fab26c8a489dcdd1a571)
and [PR checkout](https://github.com/vllm-project/vllm/commit/a38fc666c7cfd430d92878c26486097448844e94).
The script checks the original reserve before applying the experimental change.

```bash
export VLLM_DIR="$PWD/../vllm"       # eb8aff0a4b
export SLABS="$PWD/../vllm-slabs"   # a38fc666c7
export PY="$VLLM_DIR/.venv/bin/python"
export VLLM_TARGET_DEVICE=cpu HF_HUB_OFFLINE=1

# Arguments are layout, sample number, concurrency and policy.
# One example for GLM-5.3-Flash
bash samples/replay.sh glm 6 8 shared

# Top panel
for model in q38 glm kimi3 kimi31 ergo inkling2; do
    for policy in main exclusive shared; do
        bash samples/replay.sh "$model" 6 8 "$policy"
    done
done
for model in q38 glm; do
    for policy in exclusive-ring1 shared-ring1; do
        bash samples/replay.sh "$model" 6 8 "$policy"
    done
done

# Bottom panel
for policy in main exclusive shared exclusive-ring1 shared-ring1; do
    bash samples/replay.sh q38 4 16 "$policy"
    bash samples/replay.sh q38 4 32 "$policy"
done
```

Check `artifacts/glm-agent-6-c8-shared.json` against [expected results](expected.csv).
The CSV includes the layout key used by the script, token counts, preemptions
and a signature for checking the exact scheduling sequence. Qwen keeps its
original filenames without a layout prefix, and `bash samples/qwen.sh 6 8 shared`
still works.

[The script](replay.sh) runs `replay.py` with a 1,048,576-token context, a
16,384-token batch budget and `--overlap`. This infers reply tokens from
the next prompt where possible. The trace has no recorded reply IDs.
Requests follow session dependencies and ignore wall-clock arrival times.

**Ring = 1** changes only the circular buffer pool's `slab_reserve` from
4,096 to one in the replay process. The ring holds one block per request.
For Qwen the original estimate exceeded the entire 3,671-slab pool, limiting
fresh slab allocations and forcing reuse of cached attention blocks. This is a
diagnostic override. The script leaves both vLLM checkouts untouched.

## Source and verification

The samples are derived from [SemiAnalysis CC Traces — Weka](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729)
under the [Apache License 2.0](LICENSE). We selected and reordered requests,
flattened subagents, qualified block hashes by session and retained timing,
request identifiers and output lengths. No prompt text or weights are needed.
To rebuild the samples, follow [Replay AgentX](../README.md#replay-agentx)
and compare the uncompressed files against these SHA-256 digests.

```text
263335fc11fd8b2599a0f83eb469c7879820992a3a6092f38094fc5c46aea08b  agent-6.jsonl
0aa43459ad131b71e4b586b9bef75762d11e15ca6786909ed5d3f2067e19078d  agent-4.jsonl
```
