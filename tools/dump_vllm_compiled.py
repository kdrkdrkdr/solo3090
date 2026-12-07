"""vLLM 서빙 경로 (inductor 컴파일 + piecewise, 설정은 serve31_vllm.sh 와 같음) 의 층별 값 덤프.
어텐션·KV 쓰기는 graph 를 자르는 op 라 컴파일 밖에서 파이썬으로 불림 → 거기서 q, k, v, 어텐션 출력을 기록.
대상: 소설 요청 0 의 첫 프리필 조각 (512 토큰, graph 없는 컴파일 경로). 층마다 첫 호출만.
출력: bench/out/vllm_compiled_layers.pt  {"ids": 첫 조각 토큰, "q{i}", "k{i}", "v{i}", "o{i}" (bf16), "logits_in", "logits"}
"""
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402
from vllm.v1.attention.backends import triton_attn as TA  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
reqs = torch.load(os.path.join(ROOT, "bench/out/novel_prompts.pt"))
ids = reqs[0]["prompt_ids"]
store = {}


def _lid(layer):
    """층 이름 그대로 키로 씀 (본 모델 / 추측 모델 구분은 나중에)."""
    return getattr(layer, "layer_name", None) or str(id(layer))


_fwd = TA.TritonAttentionImpl.forward
_upd = TA.TritonAttentionImpl.do_kv_cache_update


def fwd(self, layer, query, key, value, kv_cache, attn_metadata, output, *a, **k):
    r = _fwd(self, layer, query, key, value, kv_cache, attn_metadata, output, *a, **k)
    i = _lid(layer)
    if i is not None and f"q{i}" not in store and query.shape[0] >= 512:
        store[f"q{i}"] = query[:512].detach().clone().cpu()
        store[f"o{i}"] = output[:512].detach().clone().cpu()
    return r


def upd(self, layer, key, value, kv_cache, slot_mapping):
    i = _lid(layer)
    if i is not None and f"k{i}" not in store and key.shape[0] >= 512:
        store[f"k{i}"] = key[:512].detach().clone().cpu()
        store[f"v{i}"] = value[:512].detach().clone().cpu()
    return _upd(self, layer, key, value, kv_cache, slot_mapping)


TA.TritonAttentionImpl.forward = fwd
TA.TritonAttentionImpl.do_kv_cache_update = upd

llm = LLM(model=ROOT + "/models/gemma4-31b-w4a8", dtype="bfloat16", language_model_only=True, attention_backend="TRITON_ATTN",
          max_model_len=8192, max_num_seqs=16, max_num_batched_tokens=512, gpu_memory_utilization=0.945,
          enable_prefix_caching=True, kv_cache_dtype="int4_per_token_head", kv_cache_memory_bytes=3_200_000_000,
          speculative_config={"method": "mtp", "model": ROOT + "/models/gemma4-31b-mtp", "num_speculative_tokens": 3})
# 첫 logits 호출 (첫 조각 끝 = 조각 중간이라 1행) 기록
model = llm.llm_engine.model_executor.driver_worker.worker.model_runner.model
names = [n for n, _ in model.named_modules()][:5]
print("model", type(model).__name__, names, flush=True)
_cl = model.compute_logits


def cl(h):
    out = _cl(h)
    if "logits_in" not in store:
        store["logits_in"] = h.detach().clone().cpu()
        store["logits"] = out.detach().clone().cpu()
    return out


model.compute_logits = cl
store.clear()        # 녹화·워밍업 때 기록된 것 버림
llm.generate([TokensPrompt(prompt_token_ids=ids)], SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
store["ids"] = torch.tensor(ids[:512])
torch.save(store, os.path.join(ROOT, "bench/out/vllm_compiled_layers.pt"))
print("names:", sorted({k[1:] for k in store if k[0] in "qkvo" and not k.startswith("logits")})[:8],
      "layers with q:", sum(1 for k in store if k.startswith("q")), "k:", sum(1 for k in store if k.startswith("k")),
      "logits_in", tuple(store["logits_in"].shape) if "logits_in" in store else None, flush=True)
print("DUMP_DONE", flush=True)
os._exit(0)
