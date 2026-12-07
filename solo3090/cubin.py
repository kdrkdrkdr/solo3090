"""nvcc 로 만든 sm_86 cubin 을 CUDA 드라이버 API (nvcuda.dll) 로 직접 로드·실행.

PyTorch 의 CUDA 런타임 버전(13.0) 과 무관하게, 같은 primary context 에서 torch 스트림에 커널을 올림.
CUDA graph 캡처 중인 스트림에 올리면 graph 에 그대로 들어감 (Triton 과 같은 방식).
"""
import ctypes
import os
import torch

_cuda = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
CUresult = ctypes.c_int
_cuda.cuLaunchKernel.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                 ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
                                 ctypes.c_void_p]
_raw_stream = torch._C._cuda_getCurrentRawStream     # 현재 스트림 핸들 (torch.cuda.current_stream() 보다 훨씬 쌈)


def _check(r, what):
    if r != 0:
        s = ctypes.c_char_p()
        _cuda.cuGetErrorString(r, ctypes.byref(s))
        raise RuntimeError(f"{what} failed: {r} {s.value.decode() if s.value else ''}")


class Kernel:
    def __init__(self, module, name: str):
        self.fn = ctypes.c_void_p()
        _check(_cuda.cuModuleGetFunction(ctypes.byref(self.fn), module, name.encode()), f"cuModuleGetFunction({name})")
        self.name = name

    def set_max_smem(self, nbytes: int):
        # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
        _check(_cuda.cuFuncSetAttribute(self.fn, 8, ctypes.c_int(nbytes)), "cuFuncSetAttribute")

    def signature(self, *types):
        """빠른 호출 준비: 인자 타입 (ctypes.c_void_p / c_int …) 을 한 번 정해 두면, launch() 는 값만 바꿔 넣음.
        (호출마다 ctypes 객체·포인터 배열을 새로 만들면 eager 단계에서 CPU 가 GPU 를 못 따라감)"""
        self._vals = [t() for t in types]
        self._params = (ctypes.c_void_p * len(types))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in self._vals])
        return self

    def launch(self, gx: int, bx: int, smem: int, *vals):
        """1차원 grid·block, 인자는 파이썬 int (포인터는 data_ptr()). 현재 torch 스트림에 올림."""
        for v, x in zip(self._vals, vals):
            v.value = x
        r = _cuda.cuLaunchKernel(self.fn, gx, 1, 1, bx, 1, 1, smem, _raw_stream(torch.cuda.current_device()),
                                 self._params, None)
        if r:
            _check(r, f"cuLaunchKernel({self.name})")

    def __call__(self, grid, block, args, smem: int = 0, stream=None):
        """args: (ctypes 값) 리스트. torch 텐서는 ctypes.c_void_p(t.data_ptr()) 로."""
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        n = len(args)
        ptrs = (ctypes.c_void_p * n)(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        g = tuple(grid) + (1,) * (3 - len(grid))
        b = tuple(block) + (1,) * (3 - len(block))
        _check(_cuda.cuLaunchKernel(self.fn, g[0], g[1], g[2], b[0], b[1], b[2], smem, stream, ptrs, None),
               f"cuLaunchKernel({self.name})")


class Module:
    def __init__(self, path: str):
        torch.cuda.init()
        torch.empty(1, device="cuda")       # primary context 활성화 (torch 와 같은 컨텍스트)
        data = open(path, "rb").read()
        self._buf = ctypes.create_string_buffer(data, len(data))
        self.mod = ctypes.c_void_p()
        _check(_cuda.cuModuleLoadData(ctypes.byref(self.mod), self._buf), f"cuModuleLoadData({path})")
        self._k = {}

    def kernel(self, name: str) -> Kernel:
        if name not in self._k:
            self._k[name] = Kernel(self.mod, name)
        return self._k[name]


def ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())
