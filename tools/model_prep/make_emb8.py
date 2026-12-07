"""31B AWQ INT4 체크포인트의 임베딩 표(출력층과 공유)를 8비트로 줄인 사본 만들기 (2026-12-03).
- 행마다 대칭 int8 (scale = max|w|/127). 구글 공식 QAT GGUF 는 같은 표를 Q6_K 로 저장 → 8비트는 그보다 정밀.
- compressed-tensors pack-quantized 형식: weight_packed int32 [V, H/4] (값+128 을 바이트로), weight_scale bf16 [V,1], weight_shape.
- 나머지 shard 는 하드링크 (디스크 추가 사용 없음). 원본은 건드리지 않음.
- vLLM 쪽은 출력층을 이 8비트 표로 계산하도록 로컬 패치 필요 (gemma4.py, Int8TiedLMHead).
실행: python tools/model_prep/make_emb8.py [원본 폴더, 기본 models/gemma-4-31B-it-qat-w4a16-ct]  → <원본>-emb8
"""
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
import sys
SRC = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "models/gemma-4-31B-it-qat-w4a16-ct")
DST = SRC.with_name(SRC.name + "-emb8")
KEY = "model.language_model.embed_tokens.weight"


def quant_rows(w):
    V, H = w.shape
    packed = torch.empty(V, H // 4, dtype=torch.int32)
    scale = torch.empty(V, 1, dtype=torch.bfloat16)
    err = 0.0
    for s in range(0, V, 16384):
        x = w[s:s + 16384].float()
        sc_b = (x.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127.0).to(torch.bfloat16)
        q = torch.round(x / sc_b.float()).clamp(-128, 127)
        err = max(err, ((q * sc_b.float() - x).abs().amax() / x.abs().amax().clamp_min(1e-8)).item())
        packed[s:s + 16384] = (q + 128).to(torch.uint8).contiguous().view(torch.int32)
        scale[s:s + 16384] = sc_b
    print("embed", w.dtype, V, H, "max rel err", err, flush=True)
    return packed, scale, torch.tensor([V, H], dtype=torch.int64)


def main():
    DST.mkdir(exist_ok=True)
    base = KEY[: -len(".weight")]
    single = not (SRC / "model.safetensors.index.json").exists()
    for p in SRC.iterdir():   # 가중치 아닌 파일은 하드링크
        if p.is_dir() or p.name == "config.json" or p.name.endswith(".safetensors") or p.name.endswith(".index.json"):
            continue
        q = DST / p.name
        if not q.exists():
            try:
                os.link(p, q)
            except OSError:
                shutil.copy2(p, q)
    if single:
        # 단일 파일 (구글 공식 ct): 4GB 단위로 나눠 다시 씀. tied 라 lm_head.weight (임베딩과 같은 사본) 는 버림
        wm, buf, size, n = {}, {}, 0, 0
        def flush():
            nonlocal buf, size, n
            if buf:
                name = f"model-{n:05d}.safetensors"
                save_file(buf, DST / name, metadata={"format": "pt"})
                for k in buf:
                    wm[k] = name
                n += 1; buf, size = {}, 0
        with safe_open(SRC / "model.safetensors", "pt") as f:
            for k in f.keys():
                if k == "lm_head.weight":
                    continue
                if k == KEY:
                    pk, sc, sh = quant_rows(f.get_tensor(k))
                    t = {base + ".weight_packed": pk, base + ".weight_scale": sc, base + ".weight_shape": sh}
                else:
                    t = {k: f.get_tensor(k)}
                for kk, v in t.items():
                    buf[kk] = v; size += v.numel() * v.element_size()
                if size > 4e9:
                    flush()
        flush()
        json.dump({"metadata": {}, "weight_map": wm}, open(DST / "model.safetensors.index.json", "w", encoding="utf-8"), indent=2)
    else:
        idx = json.load(open(SRC / "model.safetensors.index.json", encoding="utf-8"))
        shard = idx["weight_map"][KEY]
        for p in SRC.glob("*.safetensors"):
            if p.name != shard and not (DST / p.name).exists():
                try:
                    os.link(p, DST / p.name)
                except OSError:
                    shutil.copy2(p, DST / p.name)
        out = {}
        with safe_open(SRC / shard, "pt") as f:
            meta = f.metadata()
            for k in f.keys():
                if k != KEY:
                    out[k] = f.get_tensor(k)
            pk, sc, sh = quant_rows(f.get_tensor(KEY))
        out[base + ".weight_packed"], out[base + ".weight_scale"], out[base + ".weight_shape"] = pk, sc, sh
        save_file(out, DST / shard, metadata=meta)
        wm = dict(idx["weight_map"]); del wm[KEY]
        for suf in ("weight_packed", "weight_scale", "weight_shape"):
            wm[f"{base}.{suf}"] = shard
        idx["weight_map"] = wm
        json.dump(idx, open(DST / "model.safetensors.index.json", "w", encoding="utf-8"), indent=2)
    cfg = json.load(open(SRC / "config.json", encoding="utf-8"))
    qc = cfg["quantization_config"]
    qc["config_groups"]["group_emb8"] = {
        "format": "pack-quantized", "input_activations": None, "output_activations": None,
        "targets": ["re:.*embed_tokens$"],
        "weights": {"actorder": None, "block_structure": None, "dynamic": False, "group_size": None, "num_bits": 8,
                    "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None, "strategy": "channel",
                    "symmetric": True, "type": "int", "zp_dtype": None},
    }
    json.dump(cfg, open(DST / "config.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("done", DST)


if __name__ == "__main__":
    main()
