"""Deterministic token streams for scheduler replay."""
import json
import random
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class Turn:
    prompt: list[int]
    reply: list[int]


BURSTS = ("repeat", "parallel", "short", "split")
CHATS = ("branch", "decode", "chatlong", "many")


def synthetic(kind, count, seed):
    rng = random.Random(seed)
    history = {}
    for i in range(count):
        if kind in BURSTS:
            shared = {"short": 128, "split": 6144}.get(kind, 1536)
            batch = i // (8 if kind == "repeat" else 4)
            suffix = batch if kind == "parallel" else i
            prompt = [10000 + batch] * shared + [20000 + suffix] * (
                32 if kind == "short" else 64
            )
            length = 32 if kind == "parallel" else 1
        else:
            session = i % (24 if kind == "many" else 12)
            prefix = history.get(session)
            if prefix is None or len(prefix) > 6200:
                size = rng.randrange(1800, 3300)
                if kind == "chatlong":
                    size = rng.randrange(4300, 5800)
                if kind == "many":
                    size = rng.randrange(320, 1000)
                prefix = [12000 + i] * size
            elif kind == "branch" and rng.random() < 0.45:
                prefix = prefix[: rng.randrange(800, max(801, len(prefix) - 80))]
            prompt = prefix + [24000 + i] * rng.randrange(70, 350)
            length = 192 if kind == "decode" else rng.randrange(16, 49)
        reply = [50000 + i] * length
        if kind in CHATS:
            history[session] = prompt + reply
        yield Turn(prompt, reply)


def expand(blocks):
    return [
        token for block in blocks for token in (block >> 32, block & 0xFFFFFFFF) * 32
    ]


def read_trace(path, overlap):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("Empty trace")
    sessions = defaultdict(list)
    for i, row in enumerate(rows):
        indices = sessions[row["session_id"]]
        if indices and row["ordinal"] <= rows[indices[-1]]["ordinal"]:
            raise ValueError(f"Out-of-order turn at row {i+1}")
        indices.append(i)
        if ("blocks" in row) == ("prompt_token_ids" in row):
            raise ValueError("Supply either blocks or prompt_token_ids per row")
        if (
            not row.get("blocks", row.get("prompt_token_ids"))
            or row["output_tokens"] < 1
        ):
            raise ValueError(f"Invalid prompt or output length at row {i+1}")
    following = {a: b for group in sessions.values() for a, b in zip(group, group[1:])}

    def turn(i):
        row = rows[i]
        length = row["output_tokens"]
        prompt = (
            row["prompt_token_ids"] if "blocks" not in row else expand(row["blocks"])
        )
        reply = row.get("output_token_ids")
        if reply is None and overlap and i in following:
            nxt = rows[following[i]]
            if nxt["ordinal"] == row["ordinal"] + 1:
                tokens = (
                    nxt["prompt_token_ids"]
                    if "blocks" not in nxt
                    else expand(nxt["blocks"])
                )
                if (
                    len(tokens) >= len(prompt) + length
                    and tokens[: len(prompt)] == prompt
                ):
                    reply = tokens[len(prompt) : len(prompt) + length]
        if reply is None:
            reply = [50000 + i] * length
        if len(reply) != length:
            raise ValueError(f"Reply length mismatch at row {i+1}")
        return Turn(prompt, reply)

    return turn, [group[0] for group in sessions.values()], following, len(rows)
