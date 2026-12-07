import os, psutil
me = os.getpid()
for p in psutil.process_iter(["pid", "name", "cmdline"]):
    c = p.info["cmdline"] or []
    if p.pid != me and (p.info["name"] or "").lower() == "python.exe" and "solo3090.server" in c:
        for ch in p.children(recursive=True):          # 엔진 프로세스 (spawn 자식) 도 함께
            try:
                ch.resume(); ch.kill(); print("killed engine", ch.pid)
            except Exception:
                pass
        p.resume(); p.kill(); print("killed server", p.pid)
