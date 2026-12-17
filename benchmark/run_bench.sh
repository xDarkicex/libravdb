#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
exec go run ./benchmark/cmd/report "$@"
