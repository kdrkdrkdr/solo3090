"""합친 glue 커널 하나만 몇 번 실행 (ncu 로 한 커널만 짧게 볼 때). 모델을 올리지 않고 난수 입력으로.
    ncu --kernel-name glue_gelu_had --launch-skip 2 --launch-count 1 ... python bench/micro/prof_glue.py gelu_had 64
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import torch  # noqa: E402

from solo3090 import glue  # noqa: E402

name, T = sys.argv[1], int(sys.argv[2])
kn = glue._kernels()
torch.manual_seed(0)
bf = torch.bfloat16
gs = torch.tensor(0.01, dtype=torch.float32, device="cuda")
xq = torch.empty(T * 21504, dtype=torch.int8, device="cuda")
asc = torch.empty(T, dtype=torch.float32, device="cuda")
if name == "gelu_had":
    x = torch.randn(T, 43008, device="cuda").to(bf)
    fn = lambda: kn["gelu_had"].launch(T, 672, 0, x.data_ptr(), gs.data_ptr(), xq.data_ptr(), asc.data_ptr())
elif name == "quant":
    x = torch.randn(T, 8192, device="cuda").to(bf)
    fn = lambda: kn["quant"][2].launch(T, 512, 0, x.data_ptr(), gs.data_ptr(), xq.data_ptr(), asc.data_ptr())
else:
    raise SystemExit("gelu_had | quant")
for _ in range(5):
    fn()
torch.cuda.synchronize()
os._exit(0)
