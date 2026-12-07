"""down_proj 만 블록 Hadamard 회전 + 단순 반올림 int4 (데이터 사용 없음) — W4A8 품질용 (2026-12-03).

원리: y = x Wᵀ = (x Hn)(W Hn)ᵀ  (Hn = 정규화된 Sylvester Hadamard, 블록 대각, 대칭·직교).
  - 실행 중: vLLM 이 down_proj 입력에 x Hn 을 곱함 (compressed-tensors transform, hadacore 커널)
  - 가중치: W' = W Hn 을 QAT 원본(bf16, google/gemma-4-31B-it-qat-q4_0-unquantized)에서 만들고 int4 대칭 g32 로 반올림
  → down_proj 입력의 튀는 채널(최대/중간 100~1000배)이 블록 안에 고르게 퍼져서 8비트 활성값이 덜 뭉개짐.
  나머지 층은 공식 QAT int4 그대로 (ct-emb8 사본에서 down_proj 텐서만 교체). 보정 데이터 없음.
실행: python tools/model_prep/make_rotdown.py [--block 1024]
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
UNQ = ROOT / "models/gemma-4-31B-it-qat-q4_0-unquantized"
BASE = ROOT / "models/gemma-4-31B-it-qat-w4a16-ct-emb8"
G = 32


def hadamard(n):
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=1024)
    a = ap.parse_args()
    DST = ROOT / f"models/gemma-4-31B-it-qat-w4a16-ct-emb8-rotdown{a.block}"
    DST.mkdir(exist_ok=True)
    Hn = (hadamard(a.block) / a.block ** 0.5).float().cuda()
    # 원본 bf16 down_proj 위치
    uidx = json.load(open(UNQ / "model.safetensors.index.json"))["weight_map"]
    dkeys = {k: v for k, v in uidx.items() if k.endswith("mlp.down_proj.weight") and "language_model" in k}
    print("down_proj layers", len(dkeys), flush=True)
    new = {}
    opened = {}
    for k, shard in sorted(dkeys.items(), key=lambda x: int(x[0].split(".layers.")[1].split(".")[0])):
        if shard not in opened:
            opened[shard] = safe_open(UNQ / shard, "pt")
        W = opened[shard].get_tensor(k).float().cuda()          # [N, K]
        N, K = W.shape
        Wr = (W.view(N, K // a.block, a.block) @ Hn).view(N, K)   # W Hn
        x = Wr.view(N, K // G, G)
        s = (x.abs().amax(-1, keepdim=True) / 7.0).clamp_min(1e-10)
        q = torch.round(x / s).clamp(-8, 7).to(torch.int8).view(N, K)
        rel = ((q.view(N, K // G, G).float() * s - x).norm() / x.norm()).item()
        b = k[: -len(".weight")]
        new[b + ".weight_packed"] = pack_to_int32(q.cpu(), 4)
        new[b + ".weight_scale"] = s.squeeze(-1).to(torch.bfloat16).cpu()
        new[b + ".weight_shape"] = torch.tensor([N, K], dtype=torch.int64)
        new[b + ".v_input.weight"] = hadamard(a.block).to(torch.bfloat16)
        print(k.split(".layers.")[1].split(".")[0], f"rtn rel err {rel:.4f}", flush=True)
    opened.clear()
    # 기존 ct-emb8 shard 에서 down_proj 텐서를 교체해 새로 씀
    idx = json.load(open(BASE / "model.safetensors.index.json"))
    wm = idx["weight_map"]
    for p in BASE.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name not in ("config.json", "model.safetensors.index.json"):
            q_ = DST / p.name
            if not q_.exists():
                os.link(p, q_)
    shards = sorted(set(wm.values()))
    for sh in shards:
        out = {}
        with safe_open(BASE / sh, "pt") as f:
            for k in f.keys():
                if ".mlp.down_proj." in k and "language_model" in k:
                    continue
                out[k] = f.get_tensor(k)
        # 이 shard 에 있던 층의 down_proj 를 넣음
        layers = {k.split(".mlp.down_proj.")[0] for k in wm if wm[k] == sh and ".mlp.down_proj." in k and "language_model" in k}
        for k, t in new.items():
            if k.split(".mlp.down_proj.")[0] in layers:
                out[k] = t
                wm[k] = sh
        save_file(out, DST / sh, metadata={"format": "pt"})
        print("wrote", sh, len(out), flush=True)
    idx["weight_map"] = wm
    json.dump(idx, open(DST / "model.safetensors.index.json", "w"), indent=2)
    cfg = json.load(open(BASE / "config.json"))
    cfg["quantization_config"]["transform_config"] = {"config_groups": {"v": {
        "type": "hadamard", "head_dim": a.block,
        "apply": [{"targets": ["re:.*language_model.*down_proj$"], "location": "input", "inverse": False, "ignore": []}]}}}
    json.dump(cfg, open(DST / "config.json", "w"), indent=2, ensure_ascii=False)
    print("done", DST)


if __name__ == "__main__":
    main()
