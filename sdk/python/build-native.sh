#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "$(go env GOOS)" in
  darwin) ext=dylib ;;
  linux) ext=so ;;
  windows) ext=dll ;;
  *) echo "Unsupported native platform" >&2; exit 1 ;;
esac
mkdir -p libravdb/ext
CGO_ENABLED=1 go build -buildmode=c-shared -o "libravdb/ext/libravdb.$ext" ../cgo
