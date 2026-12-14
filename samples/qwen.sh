#!/usr/bin/env bash
# Keep the original three-argument Qwen commands working.
exec bash samples/replay.sh q38 "$@"
