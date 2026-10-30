#!/usr/bin/env bash
# Points git at the versioned hooks directory.
set -euo pipefail
cd "$(dirname "$0")/.."
git config core.hooksPath .githooks
echo "git hooks installed (core.hooksPath=.githooks)"
