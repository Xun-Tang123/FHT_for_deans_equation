#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python -m sphinx -b html docs docs/_build/html
python -m sphinx -b xml docs docs/_build/xml
cp docs/llms.txt docs/_build/html/llms.txt
cp docs/llms.txt docs/_build/xml/llms.txt
