#! /usr/bin/bash
set -e

repo_root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$repo_root:$repo_root/plugins"
export MYPYPATH="$repo_root/plugins"
mypy --package xtuner.v1
