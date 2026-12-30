#!/usr/bin/env bash
# Get the second model (OneJev1.6-4B, Apache-2.0) and its server (Flide) for `benchmarks.with_second_model`.
# Usage: bash benchmarks/get_second_model.sh FOLDER [PYTHON]
set -euo pipefail
mkdir -p "$1"; cd "$1"; python=${2:-python3}
[ -x flide/bin/flide ] || { "$python" -m venv flide; flide/bin/python -m pip install -q flide==0.2.6 torch==2.15.0 torchvision==0.29.2 transformers==5.27.1; }
flide/bin/hf download OmniJev/OneJev1.6-4B --revision ff7ed7ecce2bfa065b8c88332fe6b634539349a9 --local-dir onejev-4b
