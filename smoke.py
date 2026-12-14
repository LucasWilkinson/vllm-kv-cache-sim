"""Check a fresh local kvsim server launched with the README settings."""

import argparse
import json
import re
from urllib.request import Request, urlopen


def check(url, expected_blocks):
    if expected_blocks is not None:
        with urlopen(f"{url}/metrics", timeout=10) as response:
            line = next(
                line for line in response if line.startswith(b"vllm:cache_config_info{")
            )
        match = re.search(rb'num_gpu_blocks="([0-9]+)"', line)
        assert match and int(match[1]) == expected_blocks, line

    def hits():
        with urlopen(f"{url}/metrics", timeout=10) as r:
            return sum(
                float(line.split()[-1])
                for line in r.read().decode().splitlines()
                if line.startswith("vllm:prefix_cache_hits_total{")
            )

    def post(endpoint, **options):
        body = json.dumps(dict(model="kvsim", max_tokens=13, **options)).encode()
        return urlopen(
            Request(f"{url}/v1/{endpoint}", body, {"Content-Type": "application/json"}),
            timeout=60,
        )

    prompt = list(range(5000, 10000))
    for _ in range(2):
        before = hits()
        with post("completions", prompt=prompt) as r:
            result = json.load(r)
        assert result["usage"]["prompt_tokens"] == len(prompt), result
        assert result["usage"]["completion_tokens"] == 13, result
        assert result["choices"][0]["finish_reason"] == "length", result
    reused = hits() - before
    assert 0 < reused < len(prompt), reused
    with post(
        "chat/completions",
        messages=[{"role": "user", "content": "Hello"}],
        stream=True,
        stream_options={"include_usage": True},
    ) as r:
        events = [line[6:].strip() for line in r if line.startswith(b"data: ")]
    assert events[-1] == b"[DONE]"
    chunks = [json.loads(line) for line in events[:-1]]
    assert chunks[-1]["usage"]["completion_tokens"] == 13
    assert any(
        choice["delta"].get("content")
        for chunk in chunks
        for choice in chunk["choices"]
    )
    print(f"Streaming and completions passed. Reused {reused:g} prompt tokens.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--expected-blocks", type=int, help="Check the planned block or slab count"
    )
    args = parser.parse_args()
    check(args.url.rstrip("/"), args.expected_blocks)
