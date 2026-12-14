#!/usr/bin/env bash
# Run from the simulator root. Each policy gets a fresh Python process.
set -euo pipefail
sample=${1:?Expected sample number 4 or 6}
clients=${2:?Expected concurrency}
policy=${3:?Expected main, exclusive, shared, exclusive-ring1 or shared-ring1}
case "$sample:$clients" in
    6:8|4:16|4:32) ;;
    *) echo "Use 6 8, 4 16 or 4 32" >&2; exit 2 ;;
esac
case "$policy" in
    main) export PYTHONPATH="${VLLM_DIR:?Set VLLM_DIR}" ;;
    exclusive|shared|exclusive-ring1|shared-ring1)
        export PYTHONPATH="${SLABS:?Set SLABS}" ;;
    *) echo "Unknown policy $policy" >&2; exit 2 ;;
esac
export PYTHONHASHSEED=37 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p traces artifacts
trace="traces/agent-$sample.jsonl"
gzip -dc "samples/agent-$sample.jsonl.gz" > "$trace"
args=(--trace "$trace" --layout q38 --cache-bytes 107374182400 --overlap
      --context 1048576 --batch-tokens 16384 --concurrency "$clients"
      --out "artifacts/agent-$sample-c$clients-$policy.json")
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
