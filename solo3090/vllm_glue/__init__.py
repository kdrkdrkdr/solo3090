"""vLLM 서빙 경로에서 inductor 가 생성한 코드 (tools/extract_vllm_glue.py 로 복사한 것) 를 불러오는 곳.

vLLM 은 모델 forward 를 어텐션 (graph 를 자르는 op) 지점에서 잘라 조각마다 inductor 로 컴파일한다.
조각 안의 작은 연산 (RMSNorm·잔차·RoPE·GELU×up·int8 활성값 양자화 …) 은 Triton 커널로 합쳐지고, 그 합치는 방식과
합산 순서가 출력 비트를 정한다. 그래서 같은 생성 코드를, vLLM 자동 튜닝이 실제로 고른 블록 설정 그대로 쓴다.

  backbone/   본 모델 61 조각 (서로 다른 소스 6 종)
    조각 0     : 임베딩 → 층 0 앞부분 (norm, qkv, q/k/v norm, RoPE) → (k, v, q, 어텐션 출력 버퍼, 잔차)
    조각 1..59 : 층 i-1 뒷부분 (o_proj, norm·잔차, MLP, layer_scalar) + 층 i 앞부분 → 같은 5 개
    조각 60    : 층 59 뒷부분 → 최종 norm → (hidden,)
  eagle_head/ MTP 추측 모델 5 조각 (조각 2 는 조각 1 과 같은 코드)
    조각 0     : 임베딩·pre_projection → 층 0 앞부분 → (q, 어텐션 출력 버퍼, 잔차)
    조각 1..3  : 층 i-1 뒷부분 + 층 i 앞부분 → 같은 3 개
    조각 4     : 층 3 뒷부분 → norm → (norm 후 hidden, post_projection hidden)
  index.json  조각 번호 → 파일, 조각별 인자 이름 (호출 순서), 커널별 vLLM 선택 설정
"""
import json
import os
import types

import torch

from .. import w4a8

HERE = os.path.dirname(os.path.abspath(__file__))
# ours = 추측 모델 (eagle_head) 의 행렬곱 가운데 dmm.SHAPES 모양을 cuBLAS 대신 우리 커널로 (solo3090/dmm.py). 기본은 cuBLAS
_DMM = os.environ.get("SOLO_DMM", "") == "ours"


def _pin(kern, bc, name):
    """inductor CachingAutotuner 의 후보 설정을 vLLM 이 고른 하나로 줄여, 실행 중 다시 튜닝하지 않게 함."""
    cfgs = getattr(kern, "configs", None)
    if cfgs is None:
        return
    if bc is None:
        assert len(cfgs) == 1, f"{name}: 설정 후보 {len(cfgs)} 개인데 vLLM 선택 기록 없음"
        return
    sel = [c for c in cfgs
           if c.num_warps == bc["num_warps"] and c.num_stages == bc["num_stages"]
           and all(c.kwargs.get(k) == v for k, v in bc.items() if k in c.kwargs)
           and all(k in bc for k in c.kwargs)]
    assert len(sel) == 1, f"{name}: vLLM 설정 {bc} 와 맞는 후보 {len(sel)} 개"
    kern.configs = sel
    if getattr(kern, "launchers", None):
        kern.launchers = [l for l in kern.launchers if l.config is sel[0] or l.config.kwargs == sel[0].kwargs]
        assert len(kern.launchers) == 1, name


class GluePart:
    """backbone 또는 eagle_head 의 조각 모듈 묶음. run(i, args) = 조각 i 실행."""

    def __init__(self, part):
        d = os.path.join(HERE, part)
        idx = json.load(open(os.path.join(d, "index.json")))
        self.pieces = {int(k): v for k, v in idx["pieces"].items()}      # 조각 번호 → 파일
        self.args = {int(k): v for k, v in idx["args"].items()}          # 조각 번호 → 인자 이름 (호출 순서)
        self.mods = {}
        for fn, cfgs in idx["best_configs"].items():
            # Marlin 호출은 우리 W4A8 커널로 바꿔 끼움 (인자 순서 같음, solo3090/w4a8.glue_gemm)
            path = os.path.join(d, fn)
            src = open(path, encoding="utf-8").read().replace("torch.ops.vllm.marlin_gemm.default(", "_w4a8_gemm(")
            mod = types.ModuleType(f"solo3090_vllm_glue_{part}_{fn[:-3]}")
            mod.__file__ = path
            mod._w4a8_gemm = w4a8.glue_gemm
            if _DMM and part == "eagle_head":           # extern_kernels.mm(x, 뒤집은 가중치 뷰, out=) → dmm.glue_mm (같은 인자)
                from .. import dmm
                src = src.replace("extern_kernels.mm(", "_d_mm(")
                mod._d_mm = dmm.glue_mm
            exec(compile(src, path, "exec"), mod.__dict__)
            for name, bc in cfgs.items():
                _pin(getattr(mod, name), bc, f"{part}/{fn}:{name}")
            self.mods[fn] = mod

    def __len__(self):
        return len(self.pieces)

    def run(self, i, args):
        return self.mods[self.pieces[i]].call(list(args))


def rope_caches(cfg, device="cuda", n_pos=262144):
    """vLLM 과 같은 cos_sin_cache (bf16). vLLM 은 262,144 위치를 만들지만 행 i 는 i 에만 달려 있어 앞 n_pos 행만 만들어도 값이 같음
    (262,144 위치는 0.375 GiB + 만들 때 fp32 로 0.75 GiB — 최대 길이 8,192 에는 필요 없음). vLLM RoPE 클래스를 GPU 기본 장치에서 만들어 그대로 씀
    (모델 초기화와 같은 조건이라 값이 같음). 반환: {False: sliding 표 (·, 256), True: full 표 (·, 512)}."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
    from vllm.model_executor.layers.rotary_embedding.gemma4_rope import Gemma4RotaryEmbedding
    with set_current_vllm_config(VllmConfig()), torch.device(device):
        s = RotaryEmbedding(cfg.hd, cfg.hd, n_pos, cfg.theta_s, True, torch.bfloat16)
        g = Gemma4RotaryEmbedding(cfg.hd_g, int(cfg.hd_g * cfg.partial_g), n_pos, cfg.theta_g, True, torch.bfloat16)
    return {False: s.cos_sin_cache.to(torch.bfloat16).contiguous(),
            True: g.cos_sin_cache.to(torch.bfloat16).contiguous()}
