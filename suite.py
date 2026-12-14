"""Run the fixed short or AgentX regression matrix for one checkout."""
import argparse
import json
from pathlib import Path

from replay import run
from workloads import BURSTS, CHATS

SHORT = dict(
    q3=2,
    mla=2,
    dsa=2,
    gemma=200,
    q35=100,
    glm=3,
    q38=3,
    kimi3=6,
    kimi31=6,
    ergo=4,
    inkling2=16,
)
AGENT = ("q38", "glm", "kimi3", "kimi31", "ergo", "inkling2")


def cases(layout, traces):
    if not traces:
        for dense in [False, True] if layout == "gemma" else [False]:
            for kind in BURSTS + CHATS:
                n = 512 if kind in BURSTS or kind == "many" else 256
                yield (
                    SHORT[layout],
                    dict(
                        workload=kind,
                        requests=n,
                        seed=37,
                        dense=dense,
                        trace=None,
                        overlap=False,
                        context=8192,
                        batch_tokens=8192,
                        concurrency=4,
                    ),
                )
        return

    window = layout in ("ergo", "inkling2")
    tight = 100 if window else 75
    for cohort, percent, modes in [
        (0, 100, (False, True)),
        (0, 225, (False, True)),
        (9 if window else 4, 150 if window else 75, (False, True)),
        (2, 100, (False, True)),
        (6, 100, (False, True)),
        (3, tight, (False,)),
        (1, tight, (True,)),
        (5, 100, (False,)),
        (7, 225, (False,)),
    ]:
        for overlap in modes:
            yield (
                percent,
                dict(
                    trace=traces / f"agent-{cohort}.jsonl",
                    overlap=overlap,
                    context=1048576 if cohort == 4 or cohort >= 6 else 524288,
                    dense=False,
                    batch_tokens=16384,
                    concurrency=64,
                ),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--layout", choices=SHORT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    layouts = AGENT if args.traces else SHORT
    if args.layout and args.layout not in layouts:
        parser.error("No AgentX cases for this layout")
    profiles = json.loads((Path(__file__).parent / "profiles/layouts.json").read_text())
    results = []
    for name in [args.layout] if args.layout else layouts:
        profile = profiles[name]
        unit = profile["unit_bytes"]
        for pct, options in cases(name, args.traces):
            budget = round(profile["budget_bytes"] / unit * pct / 100) * unit
            result = run(
                argparse.Namespace(
                    layout=name, cache_bytes=budget, shared=args.shared, **options
                )
            )
            results.append(result)
            print(
                len(results),
                name,
                options.get("workload") or options["trace"].name,
                f"{result['hit_pct']:.2f}%",
                result["steps"],
                flush=True,
            )
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
