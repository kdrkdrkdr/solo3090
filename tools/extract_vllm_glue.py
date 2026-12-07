"""vLLM 서빙 경로의 inductor 생성 코드 (조각별 모듈 + 커널) 와 vLLM 이 고른 자동 튜닝 설정을 solo3090 안으로 복사.

입력: ~/.cache/vllm/torch_compile_cache/<hash>/rank_0_0/<backbone|eagle_head>/artifact_compile_range_1_512_subgraph_<i>
      (vLLM 이 serve31 설정으로 한 번 실행되며 만든 것). 각 파일 안에 생성 모듈 소스가 통째로 들어 있음.
      커널마다 "# kernel path: ...py" 주석 → 같은 이름 .best_config = vLLM 이 실제로 고른 블록 설정.
출력: solo3090/vllm_glue/<part>/piece_<k>.py (내용이 같은 조각은 한 파일), index.json
      {"pieces": [파일 이름 per subgraph], "best_configs": {파일: {커널 이름: config}}}
"""
import argparse
import hashlib
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=os.path.expanduser("~/.cache/vllm/torch_compile_cache/dd7c0f245f/rank_0_0"))
ap.add_argument("--out", default=os.path.join(ROOT, "solo3090", "vllm_glue"))
a = ap.parse_args()


def module_source(b):
    s = b.find(b"# AOT ID")
    assert s >= 0
    e = b.find(b"compiled_module_main", s)
    e = b.find(b"compiled_module_main", e + 1)
    e = b.find(b"\n", e)
    return b[s:e + 1].decode("utf-8")


def kernel_configs(src):
    """커널 이름 → vLLM 이 고른 설정 (.best_config). 주석 '# kernel path: X.py' 바로 뒤의 'name = async_compile.triton('name''."""
    out = {}
    for m in re.finditer(r"# kernel path: (.+?\.py)\n(?:#.*\n)*(\w+) = async_compile\.triton\(", src):
        path, name = m.group(1), m.group(2)
        # .best_config 는 커널 .py 와 같은 폴더에 다른 해시 이름으로 저장됨 (폴더 안 .py 가 하나일 때 그 커널 것)
        d = os.path.dirname(path)
        fs = os.listdir(d) if os.path.isdir(d) else []
        pys = [f for f in fs if f.endswith(".py")]
        bcs = [f for f in fs if f.endswith(".best_config")]
        if len(pys) == 1 and len(bcs) == 1:
            out[name] = json.load(open(os.path.join(d, bcs[0])))
        else:
            assert not bcs, (path, fs)
            out[name] = None
    return out


index = {}
for part in ("backbone", "eagle_head"):
    d = os.path.join(a.cache, part)
    if not os.path.isdir(d):
        continue
    od = os.path.join(a.out, part)
    os.makedirs(od, exist_ok=True)
    idxs = sorted(int(f.rsplit("_", 1)[1]) for f in os.listdir(d) if f.startswith("artifact_compile_range_1_512_subgraph_"))
    n = len(idxs)
    seen, pieces, cfgs = {}, {}, {}
    for i in idxs:
        b = open(os.path.join(d, f"artifact_compile_range_1_512_subgraph_{i}"), "rb").read()
        src = module_source(b)
        norm = re.sub(r"# kernel path: .+\n", "", src)
        norm = re.sub(r"# AOT ID: .+\n", "", norm)
        h = hashlib.sha256(norm.encode()).hexdigest()[:12]
        if h not in seen:
            fn = f"piece_{len(seen):02d}.py"
            seen[h] = fn
            open(os.path.join(od, fn), "w", encoding="utf-8").write(src)
            cfgs[fn] = kernel_configs(src)
        pieces[i] = seen[h]
    # 조각 i = computation_graph.py 의 submod_{2i} (사이 홀수 submod 는 어텐션 = graph 를 자르는 op). 인자 이름 순서 = 호출 인자 순서
    gsrc = open(os.path.join(d, "computation_graph.py"), encoding="utf-8").read()
    args, rets = {}, {}
    def body(k):
        mm = re.search(r"class submod_%d\(.*?\n(\s+def forward\(self, (.*?)\):\n.*?)(?=\n    class submod_|\Z)" % k, gsrc, re.S)
        return mm

    nsub = len(re.findall(r"class submod_(\d+)\(", gsrc))
    for i in range((nsub + 1) // 2):
        mm = body(2 * i)
        args[i] = re.findall(r'(\w+)\s*:\s*(?:"[^"]*"|[\w.]+)', mm.group(2))
        if i not in pieces:
            # vLLM 이 같은 그래프의 컴파일 결과를 재사용한 조각 (층 번호만 다름) → 구조가 같은 앞 조각 파일
            def norm(t):
                t = t.replace("output_parallel", "hidden_states")
                t = re.sub(r"\b(output|hidden_states|getitem|synthetic_local_tmp|view|mul|add|rms_norm_default|linear|_get_data_attr)(_\d+)?_?\b", r"\1", t)
                t = re.sub(r"modules_\d+_", "modules_N_", t)
                return "\n".join(l for l in t.splitlines() if l.strip() and "# File" not in l)
            me = norm(mm.group(1))
            src_i = next(j for j in sorted(pieces) if norm(body(2 * j).group(1)) == me)
            pieces[i] = pieces[src_i]
            print(f"{part}: piece {i} reuses compiled piece {src_i} ({pieces[i]})")
    json.dump({"pieces": pieces, "args": args, "best_configs": cfgs}, open(os.path.join(od, "index.json"), "w"), indent=1)
    missing = sum(1 for f in cfgs.values() for v in f.values() if v is None)
    print(part, "subgraphs", n, "distinct", len(seen), "kernels", sum(len(f) for f in cfgs.values()), "without best_config", missing)
    index[part] = pieces
print(json.dumps(index)[:600])
