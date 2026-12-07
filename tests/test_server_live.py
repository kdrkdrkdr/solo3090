"""실제 엔진으로 서버 요청 정리 확인 (GPU 필요, tools/gpu.sh 로). 서버를 띄우고:
 1) 보통 요청   2) stop 문자열이 생성 중에 잡히는지 (completion 토큰 수, 걸린 시간)
 3) 클라이언트가 끊으면 엔진에서 중단되는지 (엔진 로그의 aborted / running)   4) 엔진 프로세스를 죽이면 503 이 오는지
실행: tools/gpu.sh python tests/test_server_live.py"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
PORT = 8011
URL = f"http://127.0.0.1:{PORT}"
env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", VLLM_MARLIN_INPUT_DTYPE="int8")
log = open(os.path.join(ROOT, "bench/out/server_live.log"), "w", encoding="utf-8")
srv = subprocess.Popen([PY, "-m", "solo3090.server", "--port", str(PORT)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)


def post(body, timeout=600):
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def health():
    try:
        with urllib.request.urlopen(URL + "/health", timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception as e:  # noqa: BLE001
        return repr(e)


def last_log(pat):
    txt = open(os.path.join(ROOT, "bench/out/server_live.log"), encoding="utf-8", errors="ignore").read()
    lines = [l for l in txt.splitlines() if pat in l]
    return lines[-1] if lines else ""


ok = True
try:
    for _ in range(120):
        if "ready in" in open(os.path.join(ROOT, "bench/out/server_live.log"), encoding="utf-8", errors="ignore").read():
            break
        if srv.poll() is not None:
            raise SystemExit("server died during startup")
        time.sleep(3)
    print("server ready, health", health())
    msg = [{"role": "user", "content": "일본의 사계절에 대해 한국어로 아주 길고 자세하게, 여러 문단으로 설명해 주세요."}]

    t = time.time(); st, r = post({"messages": msg, "max_tokens": 300})
    print(f"1) normal: status {st} tokens {r['usage']['completion_tokens']} finish {r['choices'][0]['finish_reason']} {time.time() - t:.1f}s")
    ok &= st == 200

    t = time.time(); st, r = post({"messages": msg, "max_tokens": 3000, "stop": ["\n"]})
    c = r["choices"][0]
    print(f"2) stop '\n': status {st} tokens {r['usage']['completion_tokens']} finish {c['finish_reason']} stop_reason {c['stop_reason']!r} "
          f"content has newline {'\n' in (c['message']['content'] or '')} {time.time() - t:.1f}s")
    ok &= st == 200 and c["finish_reason"] == "stop" and r["usage"]["completion_tokens"] < 400 and "\n" not in (c["message"]["content"] or "")

    s = socket.create_connection(("127.0.0.1", PORT))
    body = json.dumps({"messages": msg, "max_tokens": 4000}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    time.sleep(4)
    s.close()
    t0 = time.time()
    while time.time() - t0 < 25:
        line = last_log("aborted ")
        if " aborted 2 " in line and " running 0 " in line:
            break
        time.sleep(1)
    line = last_log("aborted ")
    print("3) disconnect: engine log ->", line[:200])
    ok &= " aborted 2 " in line and " running 0 " in line   # 2 = stop 문자열 요청 + 끊긴 요청

    eng = [c for c in psutil.Process(srv.pid).children(recursive=True) if "python" in (c.name() or "").lower()]
    for c in eng:
        c.kill()
    time.sleep(3)
    h = health()
    st, r = post({"messages": msg, "max_tokens": 10}, timeout=30)
    print(f"4) engine killed: health {h}, request status {st} {r.get('error', {}).get('message', '')[:80]}")
    ok &= h == 503 and st == 503
finally:
    for c in psutil.Process(srv.pid).children(recursive=True):
        try:
            c.kill()
        except Exception:  # noqa: BLE001
            pass
    srv.kill()
print("PASS" if ok else "FAIL")
