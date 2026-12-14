"""Extract the fixed AgentX cohorts from the public SemiAnalysis trace."""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"


def flatten(entries):
    for entry in entries:
        if entry["type"] == "subagent":
            yield from flatten(entry["requests"])
        else:
            yield entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("traces"))
    args = parser.parse_args()
    cohorts = json.loads((Path(__file__).parent / "profiles/sessions.json").read_text())
    selected = {}
    digest = hashlib.sha256()
    with args.source.open("rb") as source:
        for session, line in enumerate(source):
            digest.update(line)
            data = json.loads(line)
            if data["hash_id_scope"] != "local" or data["block_size"] != 64:
                parser.error("Expected session-local 64-token block hashes")
            entries = sorted(flatten(data["requests"]), key=lambda e: e["t"])
            valid = [(i, e) for i, e in enumerate(entries) if e["in"] and e["out"]]
            for cohort, ids in cohorts.items():
                if session not in ids:
                    continue
                start = 0 if int(cohort) < 6 else 16
                if cohort == "7":
                    start += (len(valid) - 32) // 2
                turns = valid[start : start + 16]
                if len(turns) != 16:
                    parser.error(f"Missing turns in session {session}")
                selected[cohort, session] = [
                    dict(
                        session=session,
                        session_id=data["id"],
                        ordinal=i,
                        recorded_time=e["t"],
                        blocks=[(session << 32) + x + 1024 for x in e["hash_ids"]],
                        output_tokens=e["out"],
                    )
                    for i, e in turns
                ]
    if digest.hexdigest() != SOURCE:
        parser.error("Trace checksum differs from the pinned dataset")
    args.out.mkdir(parents=True, exist_ok=True)
    for cohort, ids in cohorts.items():
        path = args.out / f"agent-{cohort}.jsonl"
        with path.open("w") as out:
            for turn in range(16):
                for session in ids:
                    print(
                        json.dumps(
                            selected[cohort, session][turn], separators=(",", ":")
                        ),
                        file=out,
                    )
        print(path)


if __name__ == "__main__":
    main()
