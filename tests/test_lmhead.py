"""출력층 argmax 커널 (solo3090/lmhead.py) 정확도 검사. 임베딩 텐서만 로드 (본 모델 전체는 안 올림).

자리수 nd (--nds 3,2) 마다:
1) 현재 경로 (B.lm_head_i8 + softcap + argmax) 와 argmax 일치율 (전체 행, 64 행씩).
   다르면 두 토큰의 softcap 후 logit (현재 경로 값) 과 fp64 정확한 z 차이.
2) 결정성: 같은 입력 두 번 → 결과 비트 동일.
3) 표본 64 행: 커널 = torch 모사 (자리수 → 정확한 정수 내적 → fp32 합침 → bf16 → softcap) 인지,
   fp64 정확값 대비 softcap 전 z 오차 (우리 bf16 반올림 전, Triton bf16 출력, fp32 행렬곱) 와 bf16 반올림 폭 비교.
hidden: 실제 마지막 층 출력 (tests/golden/layers_vllm.pt 의 layer59 → 최종 RMSNorm → bf16, 878 행) + randn.
실행: tools/gpu.sh python tests/test_lmhead.py [--nds 3,2]
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

from solo3090 import borrowed as B  # noqa: E402
from solo3090.config import MODEL_DIR  # noqa: E402
from solo3090.lmhead import LMHeadArgmax  # noqa: E402

PFX = "model.language_model."
CAP = 30.0
CH = 64                 # 행 조각
VCH = 8192              # 어휘 조각 (fp64 계산)

_DT = {"I32": torch.int32, "BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}


def _read_tensor(path, name, dev, chunk=64 << 20):
    """safetensors 텐서 하나를 파일에서 조각씩 읽어 GPU 로 (mmap 없이: 램이 부족해도 됨)."""
    import numpy as np
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n))
        e = hdr[name]
        a, b = e["data_offsets"]
        out = torch.empty(b - a, dtype=torch.uint8, device=dev)
        f.seek(8 + n + a)
        for o in range(0, b - a, chunk):
            buf = np.frombuffer(f.read(min(chunk, b - a - o)), dtype=np.uint8)
            out[o:o + len(buf)].copy_(torch.from_numpy(buf.copy()))
    return out.view(_DT[e["dtype"]]).view(e["shape"])


def load_emb(dev="cuda"):
    idx = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"]
    return [_read_tensor(os.path.join(MODEL_DIR, idx[PFX + n]), PFX + n, dev)
            for n in ("embed_tokens.weight_packed", "embed_tokens.weight_scale", "norm.weight")]


def real_hidden(norm_w, dev="cuda"):
    """골든 덤프의 마지막 층 출력 → 최종 RMSNorm (x · rsqrt(mean x² + eps) · w) → bf16."""
    p = os.path.join(ROOT, "tests/golden/layers_vllm.pt")
    if not os.path.exists(p):
        return None
    eps = json.load(open(os.path.join(MODEL_DIR, "config.json")))["text_config"]["rms_norm_eps"]
    d = torch.load(p, mmap=True, map_location="cpu")
    x = d["layer59"].to(dev).float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * norm_w.float()
    return x.to(torch.bfloat16)


def softcap_bf16(z):
    """model.py logits_from_normed 와 같은 bf16 연산."""
    return torch.tanh(z / CAP) * CAP


def emulate(h, u8, nd):
    """커널 산술을 torch 로 (radix 256, 아랫 자리 0..255, 윗 자리 부호 있음): (fp32 값 × 2^-S, fp64 정확값), s 곱하기 전."""
    x = h.float()
    amax = x.abs().amax(1)
    E = torch.frexp(amax)[1]
    E = torch.where(amax > 0, E, torch.zeros_like(E))
    S = (8 * nd - 1) - E
    X = torch.round(x * torch.pow(2.0, S.float())[:, None]).to(torch.int64)
    digs = []
    for c in range(nd):
        if c < nd - 1:
            d = X & 255
            X = X >> 8
        else:
            d = X
            assert int(d.min()) >= -128 and int(d.max()) <= 127
        digs.append(d.double())
    tsum = [128 * d.sum(1) for d in digs]
    vals, exact = [], []
    x64 = h.double()
    for v0 in range(0, u8.shape[0], VCH):
        u = u8[v0:v0 + VCH].double()
        D = [(digs[c] @ u.T - tsum[c][:, None]).float() for c in range(nd)]     # 정확한 정수
        v = D[0] + D[1] * 256.0                                                # 256 배는 정확, 반올림 1 번
        if nd == 3:
            v = v + D[2] * 65536.0
        vals.append(v * torch.pow(2.0, -S.float())[:, None])
        exact.append(x64 @ (u - 128.0).T)
    return torch.cat(vals, 1), torch.cat(exact, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nds", default="3,2")
    ap.add_argument("--nsample", type=int, default=64, help="fp64 오차를 볼 행 수")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    packed, scale, norm_w = load_emb()
    V, K = packed.shape[0], packed.shape[1] * 4
    nds = [int(x) for x in a.nds.split(",")]
    heads = {nd: LMHeadArgmax(packed, scale, softcap=CAP, nd=nd) for nd in nds}
    sv = scale.reshape(-1).float()
    u8 = packed.view(torch.uint8)
    sets = []
    hr = real_hidden(norm_w)
    if hr is not None:
        sets.append(("real", hr))
    sets.append(("randn", torch.randn(256, K, device="cuda", dtype=torch.bfloat16)))
    print(f"V={V} K={K} nds={nds}")

    with torch.inference_mode():
        for name, H in sets:
            R = H.shape[0]
            Hf = H.float()
            print(f"\n=== {name}: {R} 행, |x| 최대 {Hf.abs().max():.3g}, 평균 {Hf.abs().mean():.3g}, "
                  f"행별 최대/평균 중앙값 {(Hf.abs().amax(1) / Hf.abs().mean(1)).median():.1f}")
            # 현재 경로 (64 행씩): argmax 와 top-2 차
            ref, gap = [], []
            for r0 in range(0, R, CH):
                l = softcap_bf16(B.lm_head_i8(H[r0:r0 + CH], packed, scale))
                ref.append(l.argmax(-1))
                t2 = l.float().topk(2, -1).values
                gap.append(t2[:, 0] - t2[:, 1])
                del l
            ref, gap = torch.cat(ref), torch.cat(gap)
            print(f"현재 경로: softcap 후 1위-2위 동점 행 {int((gap == 0).sum())}/{R}, 차 < 0.25 인 행 {int((gap < 0.25).sum())}/{R}")
            for nd in nds:
                hd = heads[nd]
                ours = torch.cat([hd(H[r0:r0 + CH]) for r0 in range(0, R, CH)])
                again = torch.cat([hd(H[r0:r0 + CH]) for r0 in range(0, R, CH)])
                eq = ours == ref
                print(f"[nd={nd}] 현재 경로와 일치 {int(eq.sum())}/{R} = {100 * eq.float().mean():.2f}%, "
                      f"결정성 (두 번 같음) {bool(torch.equal(ours, again))}")
                for i in (~eq).nonzero().flatten().tolist()[:10]:
                    io, ir = int(ours[i]), int(ref[i])
                    l = softcap_bf16(B.lm_head_i8(H[i:i + 1], packed, scale))[0]
                    ex = (H[i].double() @ (u8[[io, ir]].double() - 128).T) * sv[[io, ir]].double()
                    print(f"   행 {i}: ours {io} (softcap 후 {l[io].item():.4f}) / 현재 {ir} ({l[ir].item():.4f}); "
                          f"정확한 z ours {ex[0].item():.5f} 현재 {ex[1].item():.5f} (차 {ex[0].item() - ex[1].item():+.2e})")

            # 표본: 모사 일치, fp64 오차
            m = min(a.nsample, R)
            h = H[torch.linspace(0, R - 1, m, device="cuda").long()].contiguous()
            ex_z = None
            for nd in nds:
                ours = heads[nd](h)
                val, ex = emulate(h, u8, nd)
                z = (val * sv)
                emu = softcap_bf16(z.to(torch.bfloat16)).argmax(-1)
                if ex_z is None:
                    ex_z = ex * sv.double()
                    tri = B.lm_head_i8(h, packed, scale).double()
                    f32 = torch.cat([(h.float() @ (u8[v0:v0 + VCH].float() - 128).T) for v0 in range(0, V, VCH)], 1) * sv
                    half_ulp = (ex_z.abs() * 2.0 ** -9)          # bf16 반올림 최대 오차 (상대 2^-9)
                    print(f"[표본 {m} 행] |z| 최대 {ex_z.abs().max().item():.3g}; bf16 반올림 최대 오차 평균 {half_ulp.mean().item():.3e}")
                    for nm, zz in (("Triton 출력 (bf16)", tri), ("fp32 행렬곱", f32.double())):
                        e = (zz - ex_z).abs()
                        print(f"   {nm:24s} 오차 최대 {e.max().item():.3e} 평균 {e.mean().item():.3e}")
                    del tri, f32
                e = (z.double() - ex_z).abs()
                rel = (e / (ex_z.abs() * 2.0 ** -9).clamp_min(1e-30))
                print(f"   ours nd={nd} (bf16 반올림 전)   오차 최대 {e.max().item():.3e} 평균 {e.mean().item():.3e}  "
                      f"| 오차 / bf16 반올림 폭: 중앙값 {rel.median().item():.2e}, 99.9% {rel.flatten().kthvalue(int(rel.numel() * 0.999)).values.item():.2e}"
                      f"  | 커널 = 모사 {int((emu == ours).sum())}/{m}")
                del val, ex, z, e, rel
            del ex_z


if __name__ == "__main__":
    main()
