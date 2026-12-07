"""MTP 추측 모델 (Gemma4AssistantForCausalLM: hidden 1024, 4층) 가중치와 출력층.

순전파는 vLLM 이 생성한 코드 (vllm_glue/eagle_head) 로 forward.py 의 DraftForward 가 수행한다.
- 선형층은 bf16 그대로 (vLLM 과 같음).
- 출력층: 추측 모델 자체 임베딩 (V, 1024) 을 행별 대칭 int8 로 바꿔 씀 (vLLM 로컬 패치 _maybe_build_i8_head 와 같은 변환).
- generation_config 의 suppress_tokens 는 logits 를 -inf 로.
- KV 를 갖지 않음: sliding 층은 본 모델 마지막 sliding 층 (58), full 층은 본 모델 층 59 의 KV 를 읽기만 함.
"""
import json
import os

import torch
from safetensors import safe_open

from . import borrowed as B


class Drafter:
    def __init__(self, path, target, device="cuda"):
        c = json.load(open(os.path.join(path, "config.json")))
        tc = c["text_config"]
        self.window = tc["sliding_window"]
        types = [x != "sliding_attention" for x in tc["layer_types"]]
        gen = os.path.join(path, "generation_config.json")
        sup = json.load(open(gen)).get("suppress_tokens") if os.path.exists(gen) else None
        self.suppress = torch.tensor(sup, dtype=torch.long, device=device) if sup else None

        f = safe_open(os.path.join(path, "model.safetensors"), "pt", device=device)
        g = f.get_tensor
        self.pre_proj = g("pre_projection.weight")       # (1024, 10752): [임베딩 5376 | 본 모델 hidden 5376] → 1024
        self.post_proj = g("post_projection.weight")     # (5376, 1024): 다음 추측 단계의 hidden 입력
        self.norm = g("model.norm.weight")
        self.layers = []
        for i, is_global in enumerate(types):
            p = f"model.layers.{i}."
            ly = {"global": is_global}
            for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                      "post_feedforward_layernorm"):
                ly[n] = g(p + n + ".weight")
            ly["q"] = g(p + "self_attn.q_proj.weight")
            ly["q_norm"] = g(p + "self_attn.q_norm.weight")
            ly["o"] = g(p + "self_attn.o_proj.weight")
            ly["gate_up"] = torch.cat([g(p + "mlp.gate_proj.weight"), g(p + "mlp.up_proj.weight")])
            ly["down"] = g(p + "mlp.down_proj.weight")
            ly["scalar"] = g(p + "layer_scalar")
            self.layers.append(ly)

        # int8 출력층 (행별 대칭, scale = max|w| / 127, 바이트 = q + 128)
        w = g("model.embed_tokens.weight")
        V, Hd = w.shape
        self.head_packed = torch.empty(V, Hd // 4, dtype=torch.int32, device=device)
        self.head_scale = torch.empty(V, 1, dtype=torch.bfloat16, device=device)
        for s0 in range(0, V, 32768):
            x = w[s0:s0 + 32768].float()
            sc = (x.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127.0).to(torch.bfloat16)
            q = torch.round(x / sc.float()).clamp(-128, 127)
            self.head_packed[s0:s0 + 32768] = (q + 128).to(torch.uint8).contiguous().view(torch.int32)
            self.head_scale[s0:s0 + 32768] = sc
        if os.environ.get("SOLO_DRAFT_HEAD_FULL"):       # 분석용: int8 로 줄이기 전의 출력층 (bf16, 0.5 GiB) 을 남겨 둠
            self.head_full = w
        del w

        # KV 를 빌려 오는 본 모델 층: 같은 종류의 마지막 층
        tg = target.cfg.is_global
        self.kv_src = [max(j for j, x in enumerate(tg) if x == gl) for gl in types]

    def head(self, dn):
        """norm 후 hidden → logits (bf16, vLLM compute_logits 와 같음: int8 출력층 + suppress_tokens)."""
        logits = B.lm_head_i8(dn, self.head_packed, self.head_scale)
        if self.suppress is not None:
            logits.index_fill_(1, self.suppress, -float("inf"))
        return logits
