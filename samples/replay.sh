#!/usr/bin/env bash
# Run from the simulator root. Each policy gets a fresh Python process.
set -euo pipefail
model=${1:?Expected layout name}
shift
sample=${1:?Expected sample number 4 or 6}
clients=${2:?Expected concurrency}
policy=${3:?Expected main, exclusive, shared, exclusive-ring1 or shared-ring1}
case "$model:$sample:$clients" in
    q38:6:8|q38:4:16|q38:4:32|glm:6:8|kimi3:6:8|kimi31:6:8|ergo:6:8|inkling2:6:8) ;;
    *) echo "Use sample 6 at 8 clients or Qwen sample 4 at 16 or 32" >&2; exit 2 ;;
esac
if [[ $policy == *-ring1 && $model != glm && $model != q38 ]]; then
    echo "$model has no circular buffer" >&2
    exit 2
fi
case "$policy" in
    main) export PYTHONPATH="${VLLM_DIR:?Set VLLM_DIR}" ;;
    exclusive|shared|exclusive-ring1|shared-ring1)
        export PYTHONPATH="${SLABS:?Set SLABS}" ;;
    *) echo "Unknown policy $policy" >&2; exit 2 ;;
esac
export PYTHONHASHSEED=37 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
prefix=""
if [[ $model != q38 ]]; then prefix="$model-"; fi
mkdir -p traces artifacts
trace="traces/agent-$sample.jsonl"
tmp=$(mktemp traces/replay.XXXXXXXX)
trap 'rm -f "$tmp"' EXIT
gzip -dc "samples/agent-$sample.jsonl.gz" > "$tmp"
mv "$tmp" "$trace"
args=(--trace "$trace" --layout "$model" --cache-bytes 107374182400 --overlap
      --context 1048576 --batch-tokens 16384 --concurrency "$clients"
      --out "artifacts/${prefix}agent-$sample-c$clients-$policy.json")
if [[ $policy == shared* ]]; then args+=(--shared); fi
if [[ $policy == *-ring1 ]]; then
    "${PY:?Set PY}" -c '
import replay, layout
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager

build = layout.build
def with_ring_reserve(args):
    scheduler = build(args)
    managers = scheduler.kv_cache_manager.coordinator.single_type_managers
    ring, = [m for m in managers if isinstance(m, CircularBufferManager)]
    assert ring.block_pool.slab_reserve == 4096
    ring.block_pool.slab_reserve = 1
    return scheduler

layout.build = with_ring_reserve
replay.main()
' "${args[@]}"
else
    "${PY:?Set PY}" replay.py "${args[@]}"
fi
