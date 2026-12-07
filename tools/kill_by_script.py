"""사용: python tools/kill_by_script.py <스크립트 파일 이름> — 그 스크립트를 실행 중인 python 만 (자기 자신 제외) 재개 후 종료."""
import os, sys, psutil
target = sys.argv[1]
me = os.getpid()
for p in psutil.process_iter(["pid", "name", "cmdline"]):
    try:
        cmd = p.info["cmdline"] or []
        if p.pid == me or (p.info["name"] or "").lower() != "python.exe":
            continue
        if any(a.replace("\\", "/").endswith(target) for a in cmd[1:4]):
            p.resume(); p.kill(); print("killed", p.pid, " ".join(cmd)[:80])
    except Exception as e:
        print("err", e)
