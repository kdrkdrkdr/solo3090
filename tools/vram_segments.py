"""가중치만 올린 직후 PyTorch 할당기의 세그먼트 내역 (크기별: 개수, 예약, 사용)."""
import collections
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("VLLM_MARLIN_INPUT_DTYPE", "int8")
import torch  # noqa: E402
from solo3090.config import BLOCK_SIZE, MODEL_DIR  # noqa: E402
from solo3090.model import Model  # noqa: E402

M = 2 ** 20
model = Model(MODEL_DIR, block_size=BLOCK_SIZE, defer_kv=True)
torch.cuda.synchronize()
print(f"allocated {torch.cuda.memory_allocated() / M:.0f}  reserved {torch.cuda.memory_reserved() / M:.0f} MiB")
agg = collections.defaultdict(lambda: [0, 0, 0, 0])
for seg in torch.cuda.memory_snapshot():
    sz = seg["total_size"] // M
    key = sz if sz < 400 else (sz // 100) * 100
    a = agg[(seg["segment_type"], key)]
    a[0] += 1
    a[1] += seg["total_size"]
    a[2] += seg["allocated_size"]
    a[3] += sum(1 for b in seg["blocks"] if b["state"] == "active_allocated")
print("pool   seg MiB   count   reserved MiB   used MiB   live blocks")
for (tp, k), (n, tot, used, nb) in sorted(agg.items(), key=lambda x: -x[1][1])[:30]:
    print(f"{tp:6s} {k:7d} {n:7d} {tot / M:12.0f} {used / M:10.0f} {nb:8d}")
