# solo3090 서버를 띄우고 vLLM 과 같은 소설 테스트 (15장, 동시 CONC 개, 기본 16) 실행
. "$(dirname "$0")/../tools/env.sh"
cd "$SOLO_ROOT"
"$PY" -m solo3090.server --port 8000 > bench/server.log 2>&1 &
for i in $(seq 1 90); do grep -q "^ready" bench/server.log && break; grep -q "Traceback" bench/server.log && { echo "SERVER FAILED"; exit 1; }; sleep 5; done
echo "server ready"
cd "$SOLO_ROOT/.."
"$CLIENT_PY" -u scripts/distill/novel_speed31.py --chapters 15 --conc ${CONC:-16} > solo3090/bench/novel.log 2>&1
cp work/distill/novel/speed31_out.jsonl solo3090/bench/novel_out.jsonl
echo "NOVEL RESULT $(tail -1 solo3090/bench/novel.log | cut -c1-300)"
"$PY" solo3090/tools/kill_server.py
