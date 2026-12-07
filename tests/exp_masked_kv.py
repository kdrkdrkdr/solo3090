"""가설: int4 어텐션 커널 결과가 마스크로 가린 KV 칸 (sliding 창 밖 블록, 아직 안 쓴 미래 칸) 값에 영향을 받는다.
171단계 32층 요청 9 덤프로 어텐션을 다시 계산: 우리 KV → 우리 출력? vLLM KV → vLLM 출력?
결과 (2026-12-04): vLLM KV 로 계산하면 vLLM 출력과 비트 동일, 우리 KV 에 vLLM 의 창 밖 블록 13 만 넣어도 vLLM 출력과 동일
→ 마스크된 칸 값이 결과 비트를 바꿈 → KV page 안 배치를 vLLM (LBNHC) 과 맞춘 근거.
덤프 (bench/out/dump_{vllm,solo}_at.pt) 는 커밋 33ecf6a 시점의 DUMP_AT=171,32,8 기록 장치
(tools/vllm_ref_offline.py, solo3090/glue_runtime.py) 로 만든 것 — 다시 만들려면 그 커밋의 코드를 쓸 것."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch  # noqa: E402

from solo3090 import borrowed as B  # noqa: E402

v = torch.load(os.path.join(ROOT, "bench/out/dump_vllm_at.pt"))
s = torch.load(os.path.join(ROOT, "bench/out/dump_solo_at.pt"))
dev = "cuda"
nb, bs, nkv, C = 80, 16, 16, 264
padded, hs = C // 2, C // 2 - 4
rows = slice(32, 36)
q = s["q"].reshape(s["q"].shape[0], 32, 256)[rows].contiguous().to(dev)


def run(kv_logical):
    """kv_logical: (80, tok, head, 264) 논리 순서. 우리 배치 (블록, 헤드, 토큰, C) 메모리로 만들어 같은 뷰로 계산."""
    t = torch.zeros(nb + 1, nkv, bs, C, dtype=torch.uint8, device=dev)      # 0 번 = 빈 블록
    t[1:] = kv_logical.to(dev)                     # 덤프 논리 순서 = (블록, 헤드, 토큰, C) = 우리 배치
    st = t.stride()
    f32 = torch.tensor([], dtype=torch.float32, device=dev).set_(t.untyped_storage())
    kc, vc = t.transpose(1, 2).split(padded, dim=-1)
    ks = torch.as_strided(f32, (nb + 1, bs, nkv), (st[0] // 4, st[2] // 4, st[1] // 4), hs // 4)
    vs = torch.as_strided(f32, (nb + 1, bs, nkv), (st[0] // 4, st[2] // 4, st[1] // 4), (padded + hs) // 4)
    bt = torch.zeros(1, 512, dtype=torch.int32, device=dev)
    bt[0, :nb] = torch.arange(1, nb + 1, dtype=torch.int32)
    out = torch.empty_like(q)
    cu = torch.tensor([0, 4], dtype=torch.int32, device=dev)
    su = torch.tensor([s["seq_len"]], dtype=torch.int32, device=dev)
    B.attention(q, kc, vc, out, cu, 4, su, 8192, (1023, 0), bt, ks, vs)
    return out.cpu()


ov = v["out"].reshape(v["out"].shape[0], 32, 256)[rows]
os_ = s["out"].reshape(s["out"].shape[0], 32, 256)[rows]
with torch.inference_mode():
    a = run(s["kv"][:nb])
    b = run(v["kv"][:nb])
    print("our KV  -> == our out:", torch.equal(a, os_), "| == vllm out:", torch.equal(a, ov))
    print("vLLM KV -> == vllm out:", torch.equal(b, ov), "| == our out:", torch.equal(b, os_))
    # 가린 칸만 바꿔 보기: 블록 13 만 / 블록 79 미래 칸만
    for name, idx in (("block13", (13, slice(None))), ("block79 tok4-15", (79, slice(4, 16)))):
        mix = s["kv"][:nb].clone()
        mix[idx] = v["kv"][:nb][idx]
        c = run(mix)
        print(f"ours + vLLM {name}: == vllm out {torch.equal(c, ov)}, == our out {torch.equal(c, os_)}")
os._exit(0)
