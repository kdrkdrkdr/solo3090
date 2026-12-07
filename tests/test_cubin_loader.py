"""cubin 로더 확인: 일반 실행 + CUDA graph 캡처/재생."""
import ctypes, sys, torch
ROOT = __import__("os").path.abspath(__file__ + "/../..")
sys.path.insert(0, ROOT)
from solo3090.cubin import Module, ptr
m = Module(ROOT + "/build/hello.cubin")
k = m.kernel("axpy1")
n = 1 << 20
x = torch.ones(n, device="cuda")
k(((n + 255) // 256,), (256,), [ptr(x), ctypes.c_float(2.0), ctypes.c_int(n)])
torch.cuda.synchronize()
print("direct:", x[:3].tolist(), "expect 3.0")
# CUDA graph
y = torch.ones(n, device="cuda")
g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream()
with torch.cuda.graph(g, stream=s):
    k(((n + 255) // 256,), (256,), [ptr(y), ctypes.c_float(2.0), ctypes.c_int(n)])
    y.mul_(0.5)                                # torch 연산과 섞기
g.replay(); g.replay(); torch.cuda.synchronize()
# 1 → (1*2+1)*0.5=1.5 → (1.5*2+1)*0.5=2.0
print("graph x2:", y[:3].tolist(), "expect 2.0")
print("OK" if abs(x[0].item() - 3.0) < 1e-6 and abs(y[0].item() - 2.0) < 1e-6 else "FAIL")
