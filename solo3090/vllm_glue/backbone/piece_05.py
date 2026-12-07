# AOT ID: ['60_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cpu_pinned = torch._C._dynamo.guards._empty_strided_cpu_pinned
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
empty_strided_mtia = torch._C._dynamo.guards._empty_strided_mtia
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# kernel path: <vllm-cache>\torch_compile_cache\torch_aot_compile\599425f6c670202ac2cf549aa01e1a5d6f0c8a59827a4037f35e9fb01f5891e3\inductor_cache\hh\chhxctgybetgwptnbm7f6iosrl5klb5jyspkvidxqyhc23shoqw7.py
# Topologically Sorted Source Nodes: [view, triton_kernel_wrapper_mutation], Original ATen: [aten.view, aten.as_strided, aten.clone]
# Source node to ATen node mapping:
#   triton_kernel_wrapper_mutation => as_strided_default, clone_default
#   view => view
# Graph fragment:
#   %copy_ : Tensor "bf16[s72, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=copy_]
#   %view : Tensor "bf16[s72, 16384][16384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg0_1, [-1, 16384]), kwargs = {})
#   %as_strided_default : Tensor "bf16[16384*s72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.as_strided.default](args = (%view, [%add_124], [1], 0), kwargs = {})
#   %clone_default : Tensor "bf16[16384*s72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%as_strided_default,), kwargs = {})
#   return %clone_default
triton_poi_fused_as_strided_clone_view_0 = async_compile.triton('triton_poi_fused_as_strided_clone_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_as_strided_clone_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'A5B2B6D1BC4A0E3BB0F20550F849054ED25E5B1D3C5B6766CBA814058F69760E', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 50331648}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_as_strided_clone_view_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp0, None)
''', device_str='cuda')


# Original path: <site-packages>\vllm\model_executor\layers\quantization\utils\int8_utils.py:90
_per_token_quant_int8_gs_0 = async_compile.triton('_per_token_quant_int8_gs', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[{'num_warps': 8, 'num_stages': 1}],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'kernel_name': '_per_token_quant_int8_gs_0', 'backend_hash': 'A5B2B6D1BC4A0E3BB0F20550F849054ED25E5B1D3C5B6766CBA814058F69760E', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'x_ptr': '*bf16', 'xq_ptr': '*i8', 'scale_ptr': '*fp32', 'gs_ptr': '*fp32', 'stride_x': 'i32', 'stride_xq': 'i32', 'N': 'i32', 'BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'BLOCK': 16384}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _per_token_quant_int8_gs(
    x_ptr,
    xq_ptr,
    scale_ptr,
    gs_ptr,
    stride_x,
    stride_xq,
    N,
    BLOCK: tl.constexpr,
):
    # local patch (embeddinggemma 2026-12-04): _per_token_quant_int8 + Marlin 의 `a_scales * input_global_scale`
    # (따로 돌던 1-블록 커널) 을 합침. 같은 fp32 곱 1회라 비트 동일.
    row_id = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row_id * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x)), 1e-10)
    scale_x = absmax / 127
    x_q = x * (127 / absmax)
    x_q = round_int8(x_q)
    tl.store(xq_ptr + row_id * stride_xq + cols, x_q, mask=mask)
    tl.store(scale_ptr + row_id, scale_x * tl.load(gs_ptr))

@triton.jit
def round_int8(x):
    return tl.extra.cuda.libdevice.round(x).to(tl.int8)
''', device_str='cuda')


# kernel path: <vllm-cache>\torch_compile_cache\torch_aot_compile\599425f6c670202ac2cf549aa01e1a5d6f0c8a59827a4037f35e9fb01f5891e3\inductor_cache\ek\cek3iyarntu6eslvs4fayjvhckebtloy2akodmnfiou5uhjgsxam.py
# Topologically Sorted Source Nodes: [triton_kernel_wrapper_mutation], Original ATen: [aten.as_strided, aten.view, aten.copy_]
# Source node to ATen node mapping:
#   triton_kernel_wrapper_mutation => as_strided_default_1, view_7
# Graph fragment:
#   %buf3 : Tensor  = PlaceHolder[target=buf3]
#   %copy_ : Tensor "bf16[s72, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=copy_]
#   %as_strided_default_1 : Tensor "bf16[s72, 16384][16384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.as_strided.default](args = (%clone_default, [%arg1_1, 16384], [16384, 1], 0), kwargs = {})
#   %view_7 : Tensor "bf16[s72, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%as_strided_default_1, [%arg1_1, 32, 512]), kwargs = {})
#   %copy_ : Tensor "bf16[s72, 32, 512][16384, 512, 1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%arg0_1, %view_7), kwargs = {})
#   return %buf38
triton_poi_fused_as_strided_copy__view_1 = async_compile.triton('triton_poi_fused_as_strided_copy__view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_as_strided_copy__view_1', 'mutated_arg_names': ['out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'A5B2B6D1BC4A0E3BB0F20550F849054ED25E5B1D3C5B6766CBA814058F69760E', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 33554432}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_as_strided_copy__view_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp0, None)
''', device_str='cuda')


# kernel path: <vllm-cache>\torch_compile_cache\torch_aot_compile\599425f6c670202ac2cf549aa01e1a5d6f0c8a59827a4037f35e9fb01f5891e3\inductor_cache\up\cup5b6g6lr2vlr2jjbmhpqlgwwtf5acrsnvdhvpdud2nauyeiktj.py
# Topologically Sorted Source Nodes: [rms_norm_default, add, rms_norm_default_1, triton_kernel_wrapper_mutation_1], Original ATen: [vllm_ir.rms_norm, aten.add]
# Source node to ATen node mapping:
#   add => add_30
#   rms_norm_default => add_tensor_3, convert_element_type_default_6, convert_element_type_default_7, mean_dim_3, mul_tensor_6, mul_tensor_7, pow_tensor_scalar_3, rsqrt_default_3
#   rms_norm_default_1 => add_tensor_2, convert_element_type_default_4, convert_element_type_default_5, mean_dim_2, mul_tensor_4, mul_tensor_5, pow_tensor_scalar_2, rsqrt_default_2
#   triton_kernel_wrapper_mutation_1 => triton_kernel_wrapper_mutation_1
# Graph fragment:
#   %marlin_gemm : Tensor "bf16[s72, 5376][5376, 1]cuda:0" = PlaceHolder[target=marlin_gemm]
#   %buf9 : Tensor "f32[s72, 1][1, s72]cuda:0" = PlaceHolder[target=buf9]
#   %arg6_1 : Tensor "bf16[5376][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %arg7_1 : Tensor "bf16[s72, 5376][5376, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %buf10 : Tensor "f32[s72, 1][1, s72]cuda:0" = PlaceHolder[target=buf10]
#   %arg8_1 : Tensor "bf16[5376][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %convert_element_type_default_6 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%marlin_gemm, torch.float32), kwargs = {})
#   %pow_tensor_scalar_3 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default_6, 2), kwargs = {})
#   %mean_dim_3 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar_3, [-1], True), kwargs = {})
#   %add_tensor_3 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim_3, 1e-06), kwargs = {})
#   %rsqrt_default_3 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_3,), kwargs = {})
#   %mul_tensor_6 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_6, %rsqrt_default_3), kwargs = {})
#   %convert_element_type_default_7 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_6, torch.bfloat16), kwargs = {})
#   %mul_tensor_7 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_7, %arg6_1), kwargs = {})
#   %add_30 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_tensor_7, %arg7_1), kwargs = {})
#   %convert_element_type_default_4 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_30, torch.float32), kwargs = {})
#   %pow_tensor_scalar_2 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default_4, 2), kwargs = {})
#   %mean_dim_2 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar_2, [-1], True), kwargs = {})
#   %add_tensor_2 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim_2, 1e-06), kwargs = {})
#   %rsqrt_default_2 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_2,), kwargs = {})
#   %mul_tensor_4 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_4, %rsqrt_default_2), kwargs = {})
#   %convert_element_type_default_5 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_4, torch.bfloat16), kwargs = {})
#   %mul_tensor_5 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_5, %arg8_1), kwargs = {})
#   %triton_kernel_wrapper_mutation_1 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 240, constant_args_idx: 239, grid: [(%arg1_1, 1, 1)], tma_descriptor_metadata: {}, kwargs: {x_ptr: %mul_tensor_5, xq_ptr: %empty_2, scale_ptr: %empty_3, gs_ptr: %arg9_1}})
#   return %buf9,%buf10,%buf13
triton_red_fused_add_rms_norm_2 = async_compile.triton('triton_red_fused_add_rms_norm_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 512, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'out_ptr0': '*fp32', 'out_ptr2': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_rms_norm_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 2, 'backend_hash': 'A5B2B6D1BC4A0E3BB0F20550F849054ED25E5B1D3C5B6766CBA814058F69760E', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'add_persistent_rblock': True, 'tiling_scores': {'x': 4096, 'r0_': 22041600}}
)
@triton.jit
def triton_red_fused_add_rms_norm_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    r0_numel = 5376
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp4, xmask)
    _tmp22 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp6 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp15 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp17 = tl.load(in_ptr2 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tl.full([1, 1], 5376.0, tl.float32)
        tmp9 = (tmp4 / tmp8)
        tmp10 = tl.full([1, 1], 1e-06, tl.float32)
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp14 = tmp13.to(tl.float32)
        tmp16 = tmp14 * tmp15
        tmp18 = tmp16 + tmp17
        tmp19 = tmp18.to(tl.float32)
        tmp20 = tmp19 * tmp19
        tmp21 = tl.broadcast_to(tmp20, [XBLOCK, R0_BLOCK])
        tmp23 = _tmp22 + tmp21
        _tmp22 = tl.where(r0_mask & xmask, tmp23, _tmp22)
    tmp22 = tl.sum(_tmp22, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp24 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp33 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp35 = tl.load(in_ptr2 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp43 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp25 = tmp24.to(tl.float32)
        tmp26 = tl.full([1, 1], 5376.0, tl.float32)
        tmp27 = (tmp4 / tmp26)
        tmp28 = tl.full([1, 1], 1e-06, tl.float32)
        tmp29 = tmp27 + tmp28
        tmp30 = libdevice.rsqrt(tmp29)
        tmp31 = tmp25 * tmp30
        tmp32 = tmp31.to(tl.float32)
        tmp34 = tmp32 * tmp33
        tmp36 = tmp34 + tmp35
        tmp37 = tmp36.to(tl.float32)
        tmp38 = (tmp22 / tmp26)
        tmp39 = tmp38 + tmp28
        tmp40 = libdevice.rsqrt(tmp39)
        tmp41 = tmp37 * tmp40
        tmp42 = tmp41.to(tl.float32)
        tmp44 = tmp42 * tmp43
        tl.store(out_ptr2 + (r0_1 + 5376*x0), tmp44, r0_mask & xmask)
''', device_str='cuda')


# Original path: <site-packages>\vllm\model_executor\layers\quantization\utils\int8_utils.py:90
_per_token_quant_int8_gs_1 = async_compile.triton('_per_token_quant_int8_gs', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[{'num_warps': 8, 'num_stages': 1}],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'kernel_name': '_per_token_quant_int8_gs_1', 'backend_hash': 'A5B2B6D1BC4A0E3BB0F20550F849054ED25E5B1D3C5B6766CBA814058F69760E', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'x_ptr': '*bf16', 'xq_ptr': '*i8', 'scale_ptr': '*fp32', 'gs_ptr': '*fp32', 'stride_x': 'i32', 'stride_xq': 'i32', 'N': 'i32', 'BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'BLOCK': 8192}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _per_token_quant_int8_gs(
    x_ptr,
    xq_ptr,
    scale_ptr,
    gs_ptr,
    stride_x,
    stride_xq,
    N,
    BLOCK: tl.constexpr,
):
    # local patch (embeddinggemma 2026-12-04): _per_token_quant_int8 + Marlin 의 `a_scales * input_global_scale`
    # (따로 돌던 1-블록 커널) 을 합침. 같은 fp32 곱 1회라 비트 동일.
    row_id = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row_id * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x)), 1e-10)
    scale_x = absmax / 127
    x_q = x * (127 / absmax)
    x_q = round_int8(x_q)
    tl.store(xq_ptr + row_id * stride_xq + cols, x_q, mask=mask)
    tl.store(scale_ptr + row_id, scale_x * tl.load(gs_ptr))

@triton.jit
def round_int8(x):
    return tl.extra.cuda.libdevice.round(x).to(tl.int8)
''', device_str='cuda')


# kernel path: <vllm-cache>\torch_compile_cache\torch_aot_compile\599425f6c670202ac2cf549aa01e1a5d6f0c8a59827a4037f35e9fb01f5891e3\inductor_cache\ne\cney4k6ns5zovgnnbrid5hpftehccp6lah4ektsmsvopepz2qiid.py
# Topologically Sorted Source Nodes: [getitem, gelu, getitem_1, mul, unflatten, hadacore_transform], Original ATen: [aten.slice, aten.gelu, aten.mul, aten.view, _C.hadacore_transform]
# Source node to ATen node mapping:
#   gelu => add_64, add_65, convert_element_type, convert_element_type_1, mul_58, mul_59, mul_60, mul_61, mul_62, mul_63, tanh
#   getitem => slice_1
#   getitem_1 => slice_2
#   hadacore_transform => hadacore_transform_default
#   mul => mul_68
#   unflatten => view_28
# Graph fragment:
#   %marlin_gemm_1 : Tensor "bf16[s72, 43008][43008, 1]cuda:0" = PlaceHolder[target=marlin_gemm_1]
#   %slice_1 : Tensor "bf16[s72, 21504][43008, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%marlin_gemm_1, 1, 0, 21504), kwargs = {})
#   %convert_element_type : Tensor "f32[s72, 21504][21504, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%slice_1, torch.float32), kwargs = {})
#   %mul_62 : Tensor "f32[s72, 21504][21504, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, 0.5), kwargs = {})
#   %mul_58 : Tensor "f32[s72, 21504][21504, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, %convert_element_type), kwargs = {})
#   %mul_59 : Tensor "f32[s72, 21504][21504, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_58, %convert_element_type), kwargs = {})
#   %mul_60 : Tensor "f32[s72, 21504][21504, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_59, 0.044715), kwargs = {})
#   %add_64 : Tensor "f32[s72, 21504][21504, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type, %mul_60), kwargs = {})
#   %mul_61 : Tensor "f32[s72, 21504][21504, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_64, 0.7978845608028654), kwargs = {})
#   %tanh : Tensor "f32[s72, 21504][21504, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%mul_61,), kwargs = {})
#   %add_65 : Tensor "f32[s72, 21504][21504, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%tanh, 1), kwargs = {})
#   %mul_63 : Tensor "f32[s72, 21504][21504, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_62, %add_65), kwargs = {})
#   %convert_element_type_1 : Tensor "bf16[s72, 21504][21504, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_63, torch.bfloat16), kwargs = {})
#   %slice_2 : Tensor "bf16[s72, 21504][43008, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%marlin_gemm_1, 1, 21504, 9223372036854775807), kwargs = {})
#   %mul_68 : Tensor "bf16[s72, 21504][21504, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_1, %slice_2), kwargs = {})
#   %view_28 : Tensor "bf16[s72, 21, 1024][21504, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_68, [%arg1_1, 21, 1024]), kwargs = {})
#   %hadacore_transform_default : Tensor "bf16[s72, 21, 1024][21504, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops._C.hadacore_transform.default](args = (%view_28, False), kwargs = {})
#   return %buf20
triton_poi_fused_gelu_hadacore_transform_mul_slice_view_3 = async_compile.triton('triton_poi_fused_gelu_hadacore_transform_mul_slice_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16777216}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_gelu_hadacore_transform_mul_slice_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'A5B2B6D1BC4A0E3BB0F20550F849054ED25E5B1D3C5B6766CBA814058F69760E', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 88080384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_gelu_hadacore_transform_mul_slice_view_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 21504)
    x1 = xindex // 21504
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 43008*x1), xmask).to(tl.float32)
    tmp16 = tl.load(in_ptr0 + (21504 + x0 + 43008*x1), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.full([1], 0.5, tl.float32)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp1 * tmp1
    tmp5 = tmp4 * tmp1
    tmp6 = tl.full([1], 0.044715, tl.float32)
    tmp7 = tmp5 * tmp6
    tmp8 = tmp1 + tmp7
    tmp9 = tl.full([1], 0.7978845608028654, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = libdevice.tanh(tmp10)
    tmp12 = tl.full([1], 1.0, tl.float32)
    tmp13 = tmp11 + tmp12
    tmp14 = tmp3 * tmp13
    tmp15 = tmp14.to(tl.float32)
    tmp17 = tmp15 * tmp16
    tl.store(out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# Original path: <site-packages>\vllm\model_executor\layers\quantization\utils\int8_utils.py:90
_per_token_quant_int8_gs_2 = async_compile.triton('_per_token_quant_int8_gs', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[{'num_warps': 8, 'num_stages': 1}],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'kernel_name': '_per_token_quant_int8_gs_2', 'backend_hash': 'A5B2B6D1BC4A0E3BB0F20550F849054ED25E5B1D3C5B6766CBA814058F69760E', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'x_ptr': '*bf16', 'xq_ptr': '*i8', 'scale_ptr': '*fp32', 'gs_ptr': '*fp32', 'stride_x': 'i32', 'stride_xq': 'i32', 'N': 'i32', 'BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'BLOCK': 32768}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _per_token_quant_int8_gs(
    x_ptr,
    xq_ptr,
    scale_ptr,
    gs_ptr,
    stride_x,
    stride_xq,
    N,
    BLOCK: tl.constexpr,
):
    # local patch (embeddinggemma 2026-12-04): _per_token_quant_int8 + Marlin 의 `a_scales * input_global_scale`
    # (따로 돌던 1-블록 커널) 을 합침. 같은 fp32 곱 1회라 비트 동일.
    row_id = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row_id * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x)), 1e-10)
    scale_x = absmax / 127
    x_q = x * (127 / absmax)
    x_q = round_int8(x_q)
    tl.store(xq_ptr + row_id * stride_xq + cols, x_q, mask=mask)
    tl.store(scale_ptr + row_id, scale_x * tl.load(gs_ptr))

@triton.jit
def round_int8(x):
    return tl.extra.cuda.libdevice.round(x).to(tl.int8)
''', device_str='cuda')


# kernel path: <vllm-cache>\torch_compile_cache\torch_aot_compile\599425f6c670202ac2cf549aa01e1a5d6f0c8a59827a4037f35e9fb01f5891e3\inductor_cache\el\celphorx5zvqcvz3lbtx6mibajj56anvtbxqiojmmz5x4zxsxhfc.py
# Topologically Sorted Source Nodes: [rms_norm_default, add, rms_norm_default_2, add_1, mul_1, rms_norm_default_3], Original ATen: [vllm_ir.rms_norm, aten.add, aten.mul]
# Source node to ATen node mapping:
#   add => add_30
#   add_1 => add_113
#   mul_1 => mul_109
#   rms_norm_default => add_tensor_3, convert_element_type_default_6, convert_element_type_default_7, mean_dim_3, mul_tensor_6, mul_tensor_7, pow_tensor_scalar_3, rsqrt_default_3
#   rms_norm_default_2 => add_tensor_1, convert_element_type_default_2, convert_element_type_default_3, mean_dim_1, mul_tensor_2, mul_tensor_3, pow_tensor_scalar_1, rsqrt_default_1
#   rms_norm_default_3 => add_tensor, convert_element_type_default, convert_element_type_default_1, mean_dim, mul_tensor, mul_tensor_1, pow_tensor_scalar, rsqrt_default
# Graph fragment:
#   %marlin_gemm_2 : Tensor "bf16[s72, 5376][5376, 1]cuda:0" = PlaceHolder[target=marlin_gemm_2]
#   %buf34 : Tensor "f32[s72, 1][1, s72]cuda:0" = PlaceHolder[target=buf34]
#   %arg17_1 : Tensor "bf16[5376][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %marlin_gemm : Tensor "bf16[s72, 5376][5376, 1]cuda:0" = PlaceHolder[target=marlin_gemm]
#   %buf9 : Tensor "f32[s72, 1][1, s72]cuda:0" = PlaceHolder[target=buf9]
#   %arg6_1 : Tensor "bf16[5376][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %arg7_1 : Tensor "bf16[s72, 5376][5376, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg18_1 : Tensor "bf16[1][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %convert_element_type_default : Tensor "f32[s72, 5376][5376, 1]cuda:0" = PlaceHolder[target=convert_element_type_default]
#   %buf36 : Tensor "f32[s72, 1][1, s72]cuda:0" = PlaceHolder[target=buf36]
#   %arg19_1 : Tensor "bf16[5376][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %convert_element_type_default_6 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%marlin_gemm, torch.float32), kwargs = {})
#   %pow_tensor_scalar_3 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default_6, 2), kwargs = {})
#   %mean_dim_3 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar_3, [-1], True), kwargs = {})
#   %add_tensor_3 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim_3, 1e-06), kwargs = {})
#   %rsqrt_default_3 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_3,), kwargs = {})
#   %mul_tensor_6 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_6, %rsqrt_default_3), kwargs = {})
#   %convert_element_type_default_7 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_6, torch.bfloat16), kwargs = {})
#   %mul_tensor_7 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_7, %arg6_1), kwargs = {})
#   %add_30 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_tensor_7, %arg7_1), kwargs = {})
#   %convert_element_type_default_2 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%marlin_gemm_2, torch.float32), kwargs = {})
#   %pow_tensor_scalar_1 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default_2, 2), kwargs = {})
#   %mean_dim_1 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar_1, [-1], True), kwargs = {})
#   %add_tensor_1 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim_1, 1e-06), kwargs = {})
#   %rsqrt_default_1 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_1,), kwargs = {})
#   %mul_tensor_2 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_2, %rsqrt_default_1), kwargs = {})
#   %convert_element_type_default_3 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_2, torch.bfloat16), kwargs = {})
#   %mul_tensor_3 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_3, %arg17_1), kwargs = {})
#   %add_113 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_tensor_3, %add_30), kwargs = {})
#   %mul_109 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_113, %arg18_1), kwargs = {})
#   %convert_element_type_default : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_109, torch.float32), kwargs = {})
#   %pow_tensor_scalar : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default, 2), kwargs = {})
#   %mean_dim : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar, [-1], True), kwargs = {})
#   %add_tensor : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim, 1e-06), kwargs = {})
#   %rsqrt_default : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor,), kwargs = {})
#   %mul_tensor : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default, %rsqrt_default), kwargs = {})
#   %convert_element_type_default_1 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor, torch.bfloat16), kwargs = {})
#   %mul_tensor_1 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_1, %arg19_1), kwargs = {})
#   return %buf34,%convert_element_type_default,%buf36,%mul_tensor_1
triton_red_fused_add_mul_rms_norm_4 = async_compile.triton('triton_red_fused_add_mul_rms_norm_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 512, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*fp32', 'in_ptr4': '*bf16', 'in_ptr5': '*bf16', 'in_ptr6': '*bf16', 'in_ptr7': '*bf16', 'out_ptr1': '*fp32', 'out_ptr3': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mul_rms_norm_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 2, 'num_reduction': 2, 'backend_hash': 'A5B2B6D1BC4A0E3BB0F20550F849054ED25E5B1D3C5B6766CBA814058F69760E', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'add_persistent_rblock': True, 'tiling_scores': {'x': 2048, 'r0_': 27557376}}
)
@triton.jit
def triton_red_fused_add_mul_rms_norm_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr1, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    r0_numel = 5376
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tmp19 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr6 + (0)).to(tl.float32)
    tmp31 = tl.broadcast_to(tmp30, [1, 1])
    _tmp36 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp6 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp15 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp17 = tl.load(in_ptr2 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp25 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp27 = tl.load(in_ptr5 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tl.full([1, 1], 5376.0, tl.float32)
        tmp9 = (tmp4 / tmp8)
        tmp10 = tl.full([1, 1], 1e-06, tl.float32)
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp14 = tmp13.to(tl.float32)
        tmp16 = tmp14 * tmp15
        tmp18 = tmp17.to(tl.float32)
        tmp20 = (tmp19 / tmp8)
        tmp21 = tmp20 + tmp10
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp18 * tmp22
        tmp24 = tmp23.to(tl.float32)
        tmp26 = tmp24 * tmp25
        tmp28 = tmp26 + tmp27
        tmp29 = tmp16 + tmp28
        tmp32 = tmp29 * tmp31
        tmp33 = tmp32.to(tl.float32)
        tmp34 = tmp33 * tmp33
        tmp35 = tl.broadcast_to(tmp34, [XBLOCK, R0_BLOCK])
        tmp37 = _tmp36 + tmp35
        _tmp36 = tl.where(r0_mask & xmask, tmp37, _tmp36)
        tl.store(out_ptr1 + (r0_1 + 5376*x0), tmp33, r0_mask & xmask)
    tmp36 = tl.sum(_tmp36, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp38 = tl.load(out_ptr1 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp46 = tl.load(in_ptr7 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp39 = tl.full([1, 1], 5376.0, tl.float32)
        tmp40 = (tmp36 / tmp39)
        tmp41 = tl.full([1, 1], 1e-06, tl.float32)
        tmp42 = tmp40 + tmp41
        tmp43 = libdevice.rsqrt(tmp42)
        tmp44 = tmp38 * tmp43
        tmp45 = tmp44.to(tl.float32)
        tmp47 = tmp45 * tmp46
        tl.store(out_ptr3 + (r0_1 + 5376*x0), tmp47, r0_mask & xmask)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1 = args
        args.clear()
        s72 = arg1_1
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf1 = empty_strided_cuda((s72, 1), (1, 1), torch.float32)
            buf12 = empty_strided_cuda((s72, 1), (1, 1), torch.float32)
            buf27 = empty_strided_cuda((s72, 1), (1, 1), torch.float32)
            buf11 = empty_strided_cuda((s72, 5376), (5376, 1), torch.int8)
            buf0 = empty_strided_cuda((s72, 16384), (16384, 1), torch.int8)
            buf26 = empty_strided_cuda((s72, 21504), (21504, 1), torch.int8)
            buf2 = empty_strided_cuda((16384*s72, ), (1, ), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view, triton_kernel_wrapper_mutation], Original ATen: [aten.view, aten.as_strided, aten.clone]
            triton_poi_fused_as_strided_clone_view_0_xnumel = 16384*s72
            stream0 = get_raw_stream(0)
            triton_poi_fused_as_strided_clone_view_0.run(arg0_1, buf2, triton_poi_fused_as_strided_clone_view_0_xnumel, stream=stream0)
            # Topologically Sorted Source Nodes: [triton_kernel_wrapper_mutation], Original ATen: [aten.as_strided]
            stream0 = get_raw_stream(0)
            _per_token_quant_int8_gs_0.run(reinterpret_tensor(buf2, (s72, 16384), (16384, 1), 0), buf0, buf1, arg2_1, 16384, 16384, 16384, s72, 1, 1, stream=stream0)
            del arg2_1
            # Topologically Sorted Source Nodes: [triton_kernel_wrapper_mutation], Original ATen: [aten.as_strided, aten.view, aten.copy_]
            triton_poi_fused_as_strided_copy__view_1_xnumel = 16384*s72
            stream0 = get_raw_stream(0)
            triton_poi_fused_as_strided_copy__view_1.run(buf2, arg0_1, triton_poi_fused_as_strided_copy__view_1_xnumel, stream=stream0)
            del arg0_1
            del buf2
            # Topologically Sorted Source Nodes: [marlin_gemm], Original ATen: [vllm.marlin_gemm]
            buf7 = torch.ops.vllm.marlin_gemm.default(buf0, arg3_1, None, arg4_1, buf1, None, arg5_1, None, 1125899907892224, s72, 5376, 16384, False, True)
            del arg3_1
            del arg4_1
            del arg5_1
            del buf0
            buf8 = buf7
            del buf7
            buf9 = reinterpret_tensor(buf1, (s72, 1), (1, s72), 0); del buf1  # reuse
            buf13 = empty_strided_cuda((s72, 5376), (5376, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [rms_norm_default, add, rms_norm_default_1, triton_kernel_wrapper_mutation_1], Original ATen: [vllm_ir.rms_norm, aten.add]
            stream0 = get_raw_stream(0)
            triton_red_fused_add_rms_norm_2.run(buf8, arg6_1, arg7_1, arg8_1, buf9, buf13, s72, 5376, stream=stream0)
            del arg8_1
            # Topologically Sorted Source Nodes: [rms_norm_default, add, rms_norm_default_1, triton_kernel_wrapper_mutation_1], Original ATen: [vllm_ir.rms_norm, aten.add]
            stream0 = get_raw_stream(0)
            _per_token_quant_int8_gs_1.run(buf13, buf11, buf12, arg9_1, 5376, 5376, 5376, s72, 1, 1, stream=stream0)
            del arg9_1
            del buf13
            # Topologically Sorted Source Nodes: [marlin_gemm_1], Original ATen: [vllm.marlin_gemm]
            buf18 = torch.ops.vllm.marlin_gemm.default(buf11, arg10_1, None, arg11_1, buf12, None, arg12_1, None, 1125899907892224, s72, 43008, 5376, False, True)
            del arg10_1
            del arg11_1
            del arg12_1
            del buf11
            del buf12
            buf19 = buf18
            del buf18
            buf20 = empty_strided_cuda((s72, 21, 1024), (21504, 1024, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [getitem, gelu, getitem_1, mul, unflatten, hadacore_transform], Original ATen: [aten.slice, aten.gelu, aten.mul, aten.view, _C.hadacore_transform]
            triton_poi_fused_gelu_hadacore_transform_mul_slice_view_3_xnumel = 21504*s72
            stream0 = get_raw_stream(0)
            triton_poi_fused_gelu_hadacore_transform_mul_slice_view_3.run(buf19, buf20, triton_poi_fused_gelu_hadacore_transform_mul_slice_view_3_xnumel, stream=stream0)
            del buf19
            # Topologically Sorted Source Nodes: [getitem, gelu, getitem_1, mul, unflatten, hadacore_transform], Original ATen: [aten.slice, aten.gelu, aten.mul, aten.view, _C.hadacore_transform]
            buf21 = torch.ops._C.hadacore_transform.default(buf20, False)
            del buf20
            buf23 = buf21
            del buf21
            # Topologically Sorted Source Nodes: [flatten, triton_kernel_wrapper_mutation_2], Original ATen: [aten.view]
            stream0 = get_raw_stream(0)
            _per_token_quant_int8_gs_2.run(reinterpret_tensor(buf23, (s72, 21504), (21504, 1), 0), buf26, buf27, arg13_1, 21504, 21504, 21504, s72, 1, 1, stream=stream0)
            del arg13_1
            del buf23
            # Topologically Sorted Source Nodes: [marlin_gemm_2], Original ATen: [vllm.marlin_gemm]
            buf32 = torch.ops.vllm.marlin_gemm.default(buf26, arg14_1, None, arg15_1, buf27, None, arg16_1, None, 1125899907892224, s72, 5376, 21504, False, True)
            del arg14_1
            del arg15_1
            del arg16_1
            del buf26
            del buf27
            buf33 = buf32
            del buf32
            buf35 = empty_strided_cuda((s72, 5376), (5376, 1), torch.float32)
            buf37 = empty_strided_cuda((s72, 5376), (5376, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [rms_norm_default, add, rms_norm_default_2, add_1, mul_1, rms_norm_default_3], Original ATen: [vllm_ir.rms_norm, aten.add, aten.mul]
            stream0 = get_raw_stream(0)
            triton_red_fused_add_mul_rms_norm_4.run(buf33, arg17_1, buf8, buf9, arg6_1, arg7_1, arg18_1, arg19_1, buf35, buf37, s72, 5376, stream=stream0)
            del arg17_1
            del arg18_1
            del arg19_1
            del arg6_1
            del arg7_1
            del buf33
            del buf35
            del buf8
            del buf9
        return (buf37, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((512, 32, 512), (16384, 512, 1), device='cuda:0', dtype=torch.bfloat16)
    arg1_1 = 512
    arg2_1 = rand_strided((), (), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((1024, 10752), (10752, 1), device='cuda:0', dtype=torch.int32)
    arg4_1 = rand_strided((512, 5376), (5376, 1), device='cuda:0', dtype=torch.bfloat16)
    arg5_1 = rand_strided((0, ), (1, ), device='cuda:0', dtype=torch.int32)
    arg6_1 = rand_strided((5376, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg7_1 = rand_strided((512, 5376), (5376, 1), device='cuda:0', dtype=torch.bfloat16)
    arg8_1 = rand_strided((5376, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg9_1 = rand_strided((), (), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((336, 86016), (86016, 1), device='cuda:0', dtype=torch.int32)
    arg11_1 = rand_strided((168, 43008), (43008, 1), device='cuda:0', dtype=torch.bfloat16)
    arg12_1 = rand_strided((0, ), (1, ), device='cuda:0', dtype=torch.int32)
    arg13_1 = rand_strided((), (), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((1344, 10752), (10752, 1), device='cuda:0', dtype=torch.int32)
    arg15_1 = rand_strided((672, 5376), (5376, 1), device='cuda:0', dtype=torch.bfloat16)
    arg16_1 = rand_strided((0, ), (1, ), device='cuda:0', dtype=torch.int32)
    arg17_1 = rand_strided((5376, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg18_1 = rand_strided((1, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg19_1 = rand_strided((5376, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
