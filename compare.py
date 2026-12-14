"""Compare two replay or suite outputs in identical case order."""
import argparse
import json
from pathlib import Path


def load(path):
    data = json.loads(path.read_text())
    return data if isinstance(data, list) else [data]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    base, candidate = load(args.baseline), load(args.candidate)
    if not base or len(base) != len(candidate):
        parser.error("Missing or unequal case counts")
    fields = ("case", "requests", "prompt_tokens", "output_tokens")
    losses = 0
    print(
        "case  layout   workload         cache GiB   hit pp     tokens     steps   preempts   CPU ms"
    )
    for i, (a, b) in enumerate(zip(base, candidate), 1):
        if any(a[k] != b[k] for k in fields):
            parser.error(f"Different inputs or budgets at case {i}")
        case = a["case"]
        hit = b["hit_pct"] - a["hit_pct"]
        tokens = b["scheduled_tokens"] - a["scheduled_tokens"]
        steps = b["steps"] - a["steps"]
        preempts = b["preemptions"] - a["preemptions"]
        worse = hit < 0 or max(tokens, steps, preempts) > 0
        losses += worse
        label = a["workload"].removesuffix(".jsonl")
        if case["overlap"]:
            label += "+reply"
        if case["dense"]:
            label += "+dense"
        print(
            f"{i:4}  {case['layout']:7} {label:16} "
            f"{case['cache_bytes']/2**30:9.2f} {hit:+8.2f} {tokens:+10} {steps:+9} "
            f"{preempts:+10} {b['cpu_ms']-a['cpu_ms']:+8.1f}",
            "*" if worse else "",
        )
    print(f"{losses}/{len(base)} cases regressed (*)")
    raise SystemExit(int(losses > 0))


if __name__ == "__main__":
    main()
