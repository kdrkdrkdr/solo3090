# solo3090 서버를 띄우고 vLLM 과 같은 소설 테스트 (15장, 동시 16) 실행
. "$(dirname "$0")/../tools/env.sh"
cd "$SOLO_ROOT"
export SOLO_NSYS=1 SOLO_PROFILE=5,45
"$NSYS" profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o bench/nsys_pw2 --force-overwrite=true "$PY" -m solo3090.server --port 8000 > bench/server.log 2>&1 &
for i in $(seq 1 120); do curl -s -m 2 localhost:8000/v1/models > /dev/null && break; sleep 5; done
echo "server ready"
cd "$SOLO_ROOT/.."
"$CLIENT_PY" -u scripts/distill/novel_speed31.py --chapters 15 --conc 16 > solo3090/bench/novel_nsys.log 2>&1
cp work/distill/novel/speed31_out.jsonl solo3090/bench/novel_out.jsonl
echo "NOVEL RESULT $(tail -1 solo3090/bench/novel_nsys.log | cut -c1-300)"
"$PY" solo3090/tools/kill_server.py
