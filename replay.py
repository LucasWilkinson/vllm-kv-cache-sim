"""Run a deterministic workload with the imported vLLM scheduler."""
import argparse
import hashlib
import json
import os
from collections import deque
from pathlib import Path
from time import thread_time_ns

from workloads import BURSTS, CHATS, read_trace, synthetic


os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def run(args):
    import vllm
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request
    from layout import PROFILE, LAYOUTS, build

    if args.layout not in LAYOUTS:
        raise ValueError(
            f"Unknown layout {args.layout}. Choose from {', '.join(LAYOUTS)}"
        )
    if args.trace:
        turn, roots, following, count = read_trace(args.trace, args.overlap)
        source = hashlib.sha256(args.trace.read_bytes()).hexdigest()
    else:
        count = args.requests
        turns = iter(synthetic(args.workload, count, args.seed))
        roots, following = range(count), {}
        source = f"{args.workload}/{args.seed}/{count}"

    ready = deque(roots)
    init_none_hash(sha256)
    scheduler = build(args)
    manager = scheduler.kv_cache_manager
    pool = getattr(manager, "slab_pool", None)
    free = pool.get_num_free_slabs if pool else manager.block_pool.get_num_free_blocks
    capacity = free()
    hasher = get_request_block_hasher(scheduler.hash_block_size, sha256)
    active = {}
    signature = hashlib.sha256()
    steps = hits = scheduled = preemptions = cpu = prompts = generated = completed = 0
    burst = not args.trace and args.workload in BURSTS

    while ready or active:
        if steps >= 3_000_000:
            raise RuntimeError("Step limit reached. Check for repeated preemptions.")
        slots = 0 if burst and active else args.concurrency - len(active)
        for _ in range(min(slots, len(ready))):
            i = ready.popleft()
            item = turn(i) if args.trace else next(turns)
            if len(item.prompt) + len(item.reply) > args.context:
                raise ValueError(f"Request {i} exceeds --context")
            params = SamplingParams(ignore_eos=True, max_tokens=len(item.reply))
            params.update_from_generation_config({}, eos_token_id=100)
            req = Request(
                request_id=str(i),
                prompt_token_ids=item.prompt,
                sampling_params=params,
                pooling_params=None,
                block_hasher=hasher,
            )
            scheduler.add_request(req)
            active[str(i)] = req, item.reply
            prompts += len(item.prompt)

        start = thread_time_ns()
        batch = scheduler.schedule()
        cpu += thread_time_ns() - start
        ids = list(batch.num_scheduled_tokens)
        if not ids:
            raise RuntimeError(f"No progress at step {steps}. Check the cache budget.")
        sampled = []
        for rid in ids:
            req, reply = active[rid]
            sampled.append(
                [reply[req.num_output_tokens]]
                if req.num_computed_tokens >= req.num_tokens
                else []
            )
        signature.update(
            repr((list(batch.num_scheduled_tokens.items()), sampled)).encode()
        )
        output = ModelRunnerOutput(req_ids=ids, sampled_token_ids=sampled)
        start = thread_time_ns()
        updates = scheduler.update_from_output(batch, output)
        cpu += thread_time_ns() - start
        steps += 1
        scheduled += batch.total_num_scheduled_tokens
        for update in updates.values():
            stats = update.scheduler_stats
            if stats is not None:
                hits += stats.prefix_cache_stats.hits
                preemptions += stats.num_preempted_reqs
        for rid in list(active):
            if rid in scheduler.requests:
                continue
            req, reply = active.pop(rid)
            if list(req.output_token_ids) != reply:
                raise RuntimeError(f"Output mismatch for request {rid}")
            generated += len(reply)
            completed += 1
            if int(rid) in following:
                ready.append(following[int(rid)])

    if completed != count or free() != capacity:
        raise RuntimeError("Request count or free capacity did not recover")
    layout = LAYOUTS[args.layout]
    budget = args.cache_bytes or layout["budget_bytes"]
    return dict(
        vllm=str(Path(vllm.__file__).resolve()),
        profile=PROFILE,
        workload=args.trace.name if args.trace else args.workload,
        shared=args.shared,
        case=dict(
            source=source,
            layout=args.layout,
            cache_bytes=budget,
            overlap=args.overlap,
            dense=args.dense,
            context=args.context,
            concurrency=args.concurrency,
            batch_tokens=args.batch_tokens,
        ),
        requests=count,
        prompt_tokens=prompts,
        output_tokens=generated,
        hits=hits,
        hit_pct=100 * hits / prompts,
        scheduled_tokens=scheduled,
        steps=steps,
        preemptions=preemptions,
        cpu_ms=cpu / 1e6,
        signature=signature.hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", default="q35")
    parser.add_argument("--cache-bytes", type=int)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--shared", action="store_true")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--trace", type=Path)
    inputs.add_argument("--workload", choices=BURSTS + CHATS, default="decode")
    parser.add_argument("--requests", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--context", type=int)
    parser.add_argument("--batch-tokens", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.trace and (args.requests is not None or args.seed is not None):
        parser.error("--requests and --seed only apply to synthetic workloads")
    if args.overlap and not args.trace:
        parser.error("--overlap requires --trace")
    for name in ("requests", "concurrency", "context", "batch_tokens", "cache_bytes"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"{name} must be positive")
    args.requests = args.requests or 256
    args.seed = 37 if args.seed is None else args.seed
    args.concurrency = args.concurrency or (64 if args.trace else 4)
    args.context = args.context or (1048576 if args.trace else 8192)
    args.batch_tokens = args.batch_tokens or (16384 if args.trace else 8192)
    result = run(args)
    data = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(data + "\n")
    print(data)


if __name__ == "__main__":
    main()
