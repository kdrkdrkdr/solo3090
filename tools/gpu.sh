#!/bin/bash
# GPU 를 쓰는 명령을 차례로: tools/gpu.sh <명령...>  (잠금 = 디렉터리 .gpulock, mkdir 은 원자적)
L="$(cd "$(dirname "$0")/.." && pwd)/.gpulock"
until mkdir "$L" 2>/dev/null; do sleep 3; done
echo "$$ $*" > "$L/owner"
trap 'rm -rf "$L"' EXIT
"$@"
