"""엔진을 만드는 단계별 VRAM (단계 끝 할당량 / 그 단계 안 최대 할당량 / 예약량 / 장치 여유). 일시적 최대가 어디서 생기는지.
실행: tools/gpu.sh python tools/vram_stages.py   (SOLO_KV_BLOCKS 로 KV 크기)"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402

G = 2 ** 30


def st(tag):
    torch.cuda.synchronize()
    free, tot = torch.cuda.mem_get_info()
    print(f"[{tag:14s}] allocated {torch.cuda.memory_allocated() / G:6.2f}  stage-max {torch.cuda.max_memory_allocated() / G:6.2f}  "
          f"reserved {torch.cuda.memory_reserved() / G:6.2f}  stage-max-reserved {torch.cuda.max_memory_reserved() / G:6.2f}  "
          f"device free {free / G:6.3f} / {tot / G:5.2f} GiB", flush=True)
    torch.cuda.reset_peak_memory_stats()


from solo3090.engine import build  # noqa: E402
import solo3090.forward as F  # noqa: E402

torch.zeros(1, device="cuda")
st("context")
if os.environ.get("VRAM_CUBLAS_FIRST"):         # cuBLAS 초기화가 쓰는 양을 따로 보려고 먼저 부름
    a = torch.randn(16, 1024, device="cuda", dtype=torch.bfloat16)
    (a @ a.t()).sum().item()
    del a
    st("cublas init")
orig = F.TargetForward.capture_pw


def cpw(self, *a, **k):
    st("before pw")
    r = orig(self, *a, **k)
    st("capture pw")
    return r


F.TargetForward.capture_pw = cpw
sched, runner = build(stage=st)
print("kv blocks", runner.m.n_blocks)
