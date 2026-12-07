# AOT ID: ['0_inference']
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


# kernel path: <vllm-cache>\torch_compile_cache\torch_aot_compile\599425f6c670202ac2cf549aa01e1a5d6f0c8a59827a4037f35e9fb01f5891e3\inductor_cache\wj\cwji3woztsrgoenxguxaejdxckrzh4nebelro7utm4ib5dsvnfvx.py
# Topologically Sorted Source Nodes: [long, triton_kernel_wrapper_mutation], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   long => convert_element_type
#   triton_kernel_wrapper_mutation => triton_kernel_wrapper_mutation_1
# Graph fragment:
#   %arg0_1 : Tensor "i32[s72][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convert_element_type : Tensor "i64[s72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg0_1, torch.int64), kwargs = {})
#   %triton_kernel_wrapper_mutation_1 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 0, constant_args_idx: 0, grid: [(%arg1_1, 6, 1)], tma_descriptor_metadata: {}, kwargs: {ids_ptr: %convert_element_type, packed_ptr: %arg2_1, scale_ptr: %arg3_1, out_ptr: %empty}})
#   return %buf1
triton_poi_fused__to_copy_0 = async_compile.triton('triton_poi_fused__to_copy_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 512}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i32', 'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'A5B2B6D1BC4A0E3BB0F20550F849054ED25E5B1D3C5B6766CBA814058F69760E', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 10240}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.int64)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# Original path: <site-packages>\vllm\model_executor\layers\quantization\compressed_tensors\compressed_tensors_embedding.py:25
_dequant_gather_kernel_0 = async_compile.triton('_dequant_gather_kernel', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'kernel_name': '_dequant_gather_kernel_0', 'backend_hash': 'A5B2B6D1BC4A0E3BB0F20550F849054ED25E5B1D3C5B6766CBA814058F69760E', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'ids_ptr': '*i64', 'packed_ptr': '*i32', 'scale_ptr': '*bf16', 'out_ptr': '*bf16', 'hidden': 'i32', 'packed_cols': 'i32', 'num_groups': 'constexpr', 'NUM_BITS': 'constexpr', 'PACK_FACTOR': 'constexpr', 'GROUP_SIZE': 'constexpr', 'BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'num_groups': 1, 'NUM_BITS': 8, 'PACK_FACTOR': 4, 'GROUP_SIZE': 0, 'BLOCK': 1024}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _dequant_gather_kernel(
    ids_ptr,
    packed_ptr,
    scale_ptr,
    out_ptr,
    hidden,
    packed_cols,
    num_groups,
    NUM_BITS: tl.constexpr,
    PACK_FACTOR: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gather embedding rows by token id, unpack int32-packed INT weights, and
    dequantize to ``out`` dtype in one pass (no int8 intermediate)."""
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col_mask = col < hidden
    tid = tl.load(ids_ptr + row).to(tl.int64)

    packed_idx = col // PACK_FACTOR
    shift = (col % PACK_FACTOR) * NUM_BITS
    packed = tl.load(
        packed_ptr + tid * packed_cols + packed_idx, mask=col_mask, other=0
    )
    q = ((packed >> shift) & ((1 << NUM_BITS) - 1)) - (1 << (NUM_BITS - 1))

    if GROUP_SIZE == 0:  # channel: one scale per row
        scale = tl.load(scale_ptr + tid)
    else:  # group: one scale per (row, group)
        grp = col // GROUP_SIZE
        scale = tl.load(scale_ptr + tid * num_groups + grp, mask=col_mask, other=0.0)

    out = q.to(tl.float32) * scale.to(tl.float32)
    tl.store(
        out_ptr + row * hidden + col, out.to(out_ptr.dtype.element_ty), mask=col_mask
    )
''', device_str='cuda')


# kernel path: <vllm-cache>\torch_compile_cache\torch_aot_compile\599425f6c670202ac2cf549aa01e1a5d6f0c8a59827a4037f35e9fb01f5891e3\inductor_cache\43\c43zusaao74mdsuscuyezfnege42pddb47mvdtqcay7pyovjmgba.py
# Topologically Sorted Source Nodes: [mul, rms_norm_default, triton_kernel_wrapper_mutation_1], Original ATen: [aten.mul, vllm_ir.rms_norm]
# Source node to ATen node mapping:
#   mul => mul_9
#   rms_norm_default => add_tensor_3, convert_element_type_default_6, convert_element_type_default_7, mean_dim_3, mul_tensor_5, mul_tensor_6, pow_tensor_scalar_3, rsqrt_default_3
#   triton_kernel_wrapper_mutation_1 => triton_kernel_wrapper_mutation
# Graph fragment:
#   %buf5 : Tensor  = PlaceHolder[target=buf5]
#   %arg4_1 : Tensor "bf16[][]cuda:0" = PlaceHolder[target=arg4_1]
#   %mul_9 : Tensor "bf16[s72, 5376][5376, 1]cuda:0" = PlaceHolder[target=mul_9]
#   %buf7 : Tensor "f32[s72, 1][1, s72]cuda:0" = PlaceHolder[target=buf7]
#   %arg5_1 : Tensor "bf16[5376][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %mul_9 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%empty, %arg4_1), kwargs = {})
#   %convert_element_type_default_6 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_9, torch.float32), kwargs = {})
#   %pow_tensor_scalar_3 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default_6, 2), kwargs = {})
#   %mean_dim_3 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar_3, [-1], True), kwargs = {})
#   %add_tensor_3 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim_3, 1e-06), kwargs = {})
#   %rsqrt_default_3 : Tensor "f32[s72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_3,), kwargs = {})
#   %mul_tensor_5 : Tensor "f32[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_6, %rsqrt_default_3), kwargs = {})
#   %convert_element_type_default_7 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_5, torch.bfloat16), kwargs = {})
#   %mul_tensor_6 : Tensor "bf16[s72, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_7, %arg5_1), kwargs = {})
#   %triton_kernel_wrapper_mutation : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 1, grid: [(%arg1_1, 1, 1)], tma_descriptor_metadata: {}, kwargs: {x_ptr: %mul_tensor_6, xq_ptr: %empty_1, scale_ptr: %empty_2, gs_ptr: %arg6_1}})
#   return %mul_9,%buf7,%buf10
triton_red_fused_mul_rms_norm_1 = async_compile.triton('triton_red_fused_mul_rms_norm_1', '''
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
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'out_ptr0': '*bf16', 'out_ptr2': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_mul_rms_norm_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 1, 'backend_hash': 'A5B2B6D1BC4A0E3BB0F20550F849054ED25E5B1D3C5B6766CBA814058F69760E', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'add_persistent_rblock': True, 'tiling_scores': {'x': 0, 'r0_': 22030848}}
)
@triton.jit
def triton_red_fused_mul_rms_norm_1(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    r0_numel = 5376
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp1 = tl.load(in_ptr1 + (0)).to(tl.float32)
    tmp2 = tl.broadcast_to(tmp1, [1, 1])
    _tmp7 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp3 = tmp0 * tmp2
        tmp4 = tmp3.to(tl.float32)
        tmp5 = tmp4 * tmp4
        tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
        tmp8 = _tmp7 + tmp6
        _tmp7 = tl.where(r0_mask & xmask, tmp8, _tmp7)
        tl.store(out_ptr0 + (r0_1 + 5376*x0), tmp3, r0_mask & xmask)
    tmp7 = tl.sum(_tmp7, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp9 = tl.load(out_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp18 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp10 = tmp9.to(tl.float32)
        tmp11 = tl.full([1, 1], 5376.0, tl.float32)
        tmp12 = (tmp7 / tmp11)
        tmp13 = tl.full([1, 1], 1e-06, tl.float32)
        tmp14 = tmp12 + tmp13
        tmp15 = libdevice.rsqrt(tmp14)
        tmp16 = tmp10 * tmp15
        tmp17 = tmp16.to(tl.float32)
        tmp19 = tmp17 * tmp18
        tl.store(out_ptr2 + (r0_1 + 5376*x0), tmp19, r0_mask & xmask)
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


# kernel path: <vllm-cache>\torch_compile_cache\torch_aot_compile\599425f6c670202ac2cf549aa01e1a5d6f0c8a59827a4037f35e9fb01f5891e3\inductor_cache\t3\ct3konfkiwvs7q3fsnsqahdinozjd3vr6zvspelu2ljertl4zz7e.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
triton_red_fused_2 = async_compile.triton('triton_red_fused_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch

@triton_heuristics.reduction(
    size_hints={'x': 16384, 'r0_': 256},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr3': '*bf16', 'xnumel_0': 'i32', 'xnumel_1': 'i32', 'xnumel_2': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'enable_fp_fusion': True, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 3, 'min_blocks': None, 'default_config': None, 'no_x_dim_0': False, 'xnumel_0': None, 'no_x_dim_1': False, 'xnumel_1': None, 'no_x_dim_2': False, 'xnumel_2': None}, 'kernel_name': 'triton_red_fused_2', 'mutated_arg_names': [], 'backend_hash': 'A5B2B6D1BC4A0E3BB0F20550F849054ED25E5B1D3C5B6766CBA814058F69760E', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_2(in_ptr0, out_ptr0, out_ptr1, out_ptr3, xnumel_0, xnumel_1, xnumel_2, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    pid = tl.program_id(0)
    num_xblocks_0 = tl.cdiv(xnumel_0, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(xnumel_1, XBLOCK)
    num_xblocks_2 = num_xblocks_1 + tl.cdiv(xnumel_2, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        r0_numel = 256
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_0
        r0_base = tl.arange(0, R0_BLOCK)[None, :]
        rbase = r0_base
        x0 = (xindex % 32)
        x1 = xindex // 32
        _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        x3 = xindex
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_2 = r0_index
            tmp0 = tl.load(in_ptr0 + (r0_2 + 256*x0 + 16384*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            tmp1 = tmp0.to(tl.float32)
            tmp2 = tmp1 * tmp1
            tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
            tmp5 = _tmp4 + tmp3
            _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
        tmp4 = tl.sum(_tmp4, 1)[:, None]
        tl.store(out_ptr0 + (x3), tmp4, xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        r0_numel = 256
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_1
        r0_base = tl.arange(0, R0_BLOCK)[None, :]
        rbase = r0_base
        x4 = (xindex % 16)
        x5 = xindex // 16
        _tmp10 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        x7 = xindex
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_6 = r0_index
            tmp6 = tl.load(in_ptr0 + (8192 + r0_6 + 256*x4 + 16384*x5), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            tmp7 = tmp6.to(tl.float32)
            tmp8 = tmp7 * tmp7
            tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
            tmp11 = _tmp10 + tmp9
            _tmp10 = tl.where(r0_mask & xmask, tmp11, _tmp10)
        tmp10 = tl.sum(_tmp10, 1)[:, None]
        tl.store(out_ptr1 + (x7), tmp10, xmask)
    elif pid < num_xblocks_2:
        pid_offset = pid - num_xblocks_1
        r0_numel = 256
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_2
        r0_base = tl.arange(0, R0_BLOCK)[None, :]
        rbase = r0_base
        x8 = (xindex % 16)
        x9 = xindex // 16
        _tmp16 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        x11 = xindex
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_10 = r0_index
            tmp12 = tl.load(in_ptr0 + (12288 + r0_10 + 256*x8 + 16384*x9), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp13 = tmp12.to(tl.float32)
            tmp14 = tmp13 * tmp13
            tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
            tmp17 = _tmp16 + tmp15
            _tmp16 = tl.where(r0_mask & xmask, tmp17, _tmp16)
        tmp16 = tl.sum(_tmp16, 1)[:, None]
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_10 = r0_index
            tmp18 = tl.load(in_ptr0 + (12288 + r0_10 + 256*x8 + 16384*x9), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            tmp19 = tmp18.to(tl.float32)
            tmp20 = tl.full([1, 1], 256.0, tl.float32)
            tmp21 = (tmp16 / tmp20)
            tmp22 = tl.full([1, 1], 1e-06, tl.float32)
            tmp23 = tmp21 + tmp22
            tmp24 = libdevice.rsqrt(tmp23)
            tmp25 = tmp19 * tmp24
            tmp26 = tmp25.to(tl.float32)
            tl.store(out_ptr3 + (r0_10 + 256*x11), tmp26, r0_mask & xmask)
    else:
        pass


def get_args():
    arg_0 = rand_strided((512, 16384), (16384, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((512, 32, 1), (32, 1, 16384), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((512, 16, 1), (16, 1, 8192), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((512, 16, 256), (4096, 256, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, 16384, 8192, 8192,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_2.run(*args, stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_2.benchmark_all_configs(*args)


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark(call, fn_args=(args,), device=cuda,rep=40)
    num_gb = 0
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: <vllm-cache>\torch_compile_cache\torch_aot_compile\599425f6c670202ac2cf549aa01e1a5d6f0c8a59827a4037f35e9fb01f5891e3\inductor_cache\cx\ccxaigl5ybq2dzbnccfowah5kbpsuzqptdk7ikojnl4zqn6xb35s.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
triton_poi_fused_3 = async_compile.triton('triton_poi_fused_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*fp32', 'in_ptr2': '*bf16', 'in_ptr3': '*i64', 'in_ptr4': '*bf16', 'in_ptr5': '*fp32', 'in_ptr6': '*bf16', 'out_ptr0': '*bf16', 'out_ptr1': '*bf16', 'out_ptr2': '*bf16', 'out_ptr3': '*bf16', 'xnumel_0': 'i32', 'xnumel_1': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'enable_fp_fusion': True, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 2, 'min_blocks': None, 'default_config': None, 'no_x_dim_0': False, 'xnumel_0': None, 'no_x_dim_1': False, 'xnumel_1': None}, 'kernel_name': 'triton_poi_fused_3', 'mutated_arg_names': [], 'backend_hash': 'A5B2B6D1BC4A0E3BB0F20550F849054ED25E5B1D3C5B6766CBA814058F69760E', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_poi_fused_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel_0, xnumel_1, XBLOCK : tl.constexpr):
    pid = tl.program_id(0)
    num_xblocks_0 = tl.cdiv(xnumel_0, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(xnumel_1, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel_0
        x0 = (xindex % 128)
        x1 = ((xindex // 128) % 32)
        x2 = xindex // 4096
        x3 = xindex // 128
        tmp0 = tl.load(in_ptr0 + (x0 + 256*x1 + 16384*x2), xmask).to(tl.float32)
        tmp2 = tl.load(in_ptr1 + (x3), xmask, eviction_policy='evict_last')
        tmp10 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp12 = tl.load(in_ptr3 + (x2), xmask, eviction_policy='evict_last')
        tmp20 = tl.load(in_ptr0 + (128 + x0 + 256*x1 + 16384*x2), xmask).to(tl.float32)
        tmp24 = tl.load(in_ptr2 + (128 + x0), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp3 = tl.full([1], 256.0, tl.float32)
        tmp4 = (tmp2 / tmp3)
        tmp5 = tl.full([1], 1e-06, tl.float32)
        tmp6 = tmp4 + tmp5
        tmp7 = libdevice.rsqrt(tmp6)
        tmp8 = tmp1 * tmp7
        tmp9 = tmp8.to(tl.float32)
        tmp11 = tmp9 * tmp10
        tmp13 = tl.full([XBLOCK], 262144, tl.int32)
        tmp14 = tmp12 + tmp13
        tmp15 = tmp12 < 0
        tmp16 = tl.where(tmp15, tmp14, tmp12)
        tl.device_assert(((0 <= tmp16) & (tmp16 < 262144)) | ~(xmask), "index out of bounds: 0 <= tmp16 < 262144")
        tmp18 = tl.load(in_ptr4 + (x0 + 256*tmp16), xmask).to(tl.float32)
        tmp19 = tmp11 * tmp18
        tmp21 = tmp20.to(tl.float32)
        tmp22 = tmp21 * tmp7
        tmp23 = tmp22.to(tl.float32)
        tmp25 = tmp23 * tmp24
        tmp26 = tl.load(in_ptr4 + (128 + x0 + 256*tmp16), xmask).to(tl.float32)
        tmp27 = tmp25 * tmp26
        tmp28 = tmp19 - tmp27
        tmp29 = tmp25 * tmp18
        tmp30 = tmp11 * tmp26
        tmp31 = tmp29 + tmp30
        tl.store(out_ptr0 + (x0 + 256*x3), tmp28, xmask)
        tl.store(out_ptr1 + (x0 + 256*x3), tmp31, xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel_1
        x4 = (xindex % 128)
        x5 = ((xindex // 128) % 16)
        x6 = xindex // 2048
        x7 = xindex // 128
        tmp32 = tl.load(in_ptr0 + (8192 + x4 + 256*x5 + 16384*x6), xmask).to(tl.float32)
        tmp34 = tl.load(in_ptr5 + (x7), xmask, eviction_policy='evict_last')
        tmp42 = tl.load(in_ptr6 + (x4), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp44 = tl.load(in_ptr3 + (x6), xmask, eviction_policy='evict_last')
        tmp52 = tl.load(in_ptr0 + (8320 + x4 + 256*x5 + 16384*x6), xmask).to(tl.float32)
        tmp56 = tl.load(in_ptr6 + (128 + x4), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp33 = tmp32.to(tl.float32)
        tmp35 = tl.full([1], 256.0, tl.float32)
        tmp36 = (tmp34 / tmp35)
        tmp37 = tl.full([1], 1e-06, tl.float32)
        tmp38 = tmp36 + tmp37
        tmp39 = libdevice.rsqrt(tmp38)
        tmp40 = tmp33 * tmp39
        tmp41 = tmp40.to(tl.float32)
        tmp43 = tmp41 * tmp42
        tmp45 = tl.full([XBLOCK], 262144, tl.int32)
        tmp46 = tmp44 + tmp45
        tmp47 = tmp44 < 0
        tmp48 = tl.where(tmp47, tmp46, tmp44)
        tl.device_assert(((0 <= tmp48) & (tmp48 < 262144)) | ~(xmask), "index out of bounds: 0 <= tmp48 < 262144")
        tmp50 = tl.load(in_ptr4 + (x4 + 256*tmp48), xmask).to(tl.float32)
        tmp51 = tmp43 * tmp50
        tmp53 = tmp52.to(tl.float32)
        tmp54 = tmp53 * tmp39
        tmp55 = tmp54.to(tl.float32)
        tmp57 = tmp55 * tmp56
        tmp58 = tl.load(in_ptr4 + (128 + x4 + 256*tmp48), xmask).to(tl.float32)
        tmp59 = tmp57 * tmp58
        tmp60 = tmp51 - tmp59
        tmp61 = tmp57 * tmp50
        tmp62 = tmp43 * tmp58
        tmp63 = tmp61 + tmp62
        tl.store(out_ptr2 + (x4 + 256*x7), tmp60, xmask)
        tl.store(out_ptr3 + (x4 + 256*x7), tmp63, xmask)
    else:
        pass


def get_args():
    arg_0 = rand_strided((512, 16384), (16384, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((512, 32, 1), (32, 1, 16384), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.int64)
    arg_4 = rand_strided((262144, 256), (256, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((512, 16, 1), (16, 1, 8192), device='cuda:0', dtype=torch.float32)
    arg_6 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_7 = rand_strided((512, 32, 128), (8192, 256, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_8 = rand_strided((512, 32, 128), (8192, 256, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_9 = rand_strided((512, 16, 128), (4096, 256, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_10 = rand_strided((512, 16, 128), (4096, 256, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7, arg_8, arg_9, arg_10, 2097152, 1048576,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_3.run(*args, stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_3.benchmark_all_configs(*args)


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark(call, fn_args=(args,), device=cuda,rep=40)
    num_gb = 0
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1 = args
        args.clear()
        s72 = arg1_1
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((s72, 5376), (5376, 1), torch.bfloat16)
            buf1 = empty_strided_cuda((s72, ), (1, ), torch.int64)
            # Topologically Sorted Source Nodes: [long, triton_kernel_wrapper_mutation], Original ATen: [aten._to_copy]
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_0.run(arg0_1, buf1, s72, stream=stream0)
            del arg0_1
            # Topologically Sorted Source Nodes: [long, triton_kernel_wrapper_mutation], Original ATen: [aten._to_copy]
            stream0 = get_raw_stream(0)
            _dequant_gather_kernel_0.run(buf1, arg2_1, arg3_1, buf0, 5376, 1344, 1, s72, 6, 1, stream=stream0)
            del arg2_1
            del arg3_1
            del buf1
            buf6 = empty_strided_cuda((s72, 5376), (5376, 1), torch.bfloat16)
            buf10 = empty_strided_cuda((s72, 5376), (5376, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [mul, rms_norm_default, triton_kernel_wrapper_mutation_1], Original ATen: [aten.mul, vllm_ir.rms_norm]
            stream0 = get_raw_stream(0)
            triton_red_fused_mul_rms_norm_1.run(buf0, arg4_1, arg5_1, buf6, buf10, s72, 5376, stream=stream0)
            del arg4_1
            del arg5_1
            del buf0
            buf8 = empty_strided_cuda((s72, 5376), (5376, 1), torch.int8)
            buf9 = empty_strided_cuda((s72, 1), (1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [rms_norm_default, triton_kernel_wrapper_mutation_1], Original ATen: [vllm_ir.rms_norm]
            stream0 = get_raw_stream(0)
            _per_token_quant_int8_gs_1.run(buf10, buf8, buf9, arg6_1, 5376, 5376, 5376, s72, 1, 1, stream=stream0)
            del arg6_1
            del buf10
            # Topologically Sorted Source Nodes: [marlin_gemm], Original ATen: [vllm.marlin_gemm]
            buf15 = torch.ops.vllm.marlin_gemm.default(buf8, arg7_1, None, arg8_1, buf9, None, arg9_1, None, 1125899907892224, s72, 16384, 5376, False, True)
            del arg7_1
            del arg8_1
            del arg9_1
            del buf8
            del buf9
            buf16 = buf15
            del buf15
            buf17 = empty_strided_cuda((s72, 32, 1), (32, 1, 32*s72), torch.float32)
            buf21 = empty_strided_cuda((s72, 16, 1), (16, 1, 16*s72), torch.float32)
            buf26 = empty_strided_cuda((s72, 16, 256), (4096, 256, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [split, unflatten, rms_norm_default_1, unflatten_1, rms_norm_default_2], Original ATen: [aten.split_with_sizes, aten.view, vllm_ir.rms_norm]
            triton_red_fused_2_xnumel_0 = 32*s72
            triton_red_fused_2_xnumel_1 = 16*s72
            triton_red_fused_2_xnumel_2 = 16*s72
            stream0 = get_raw_stream(0)
            triton_red_fused_2.run(buf16, buf17, buf21, buf26, triton_red_fused_2_xnumel_0, triton_red_fused_2_xnumel_1, triton_red_fused_2_xnumel_2, stream=stream0)
            buf20 = empty_strided_cuda((s72, 32, 256), (8192, 256, 1), torch.bfloat16)
            buf18 = reinterpret_tensor(buf20, (s72, 32, 128), (8192, 256, 1), 0)  # alias
            buf19 = reinterpret_tensor(buf20, (s72, 32, 128), (8192, 256, 1), 128)  # alias
            buf24 = empty_strided_cuda((s72, 16, 256), (4096, 256, 1), torch.bfloat16)
            buf22 = reinterpret_tensor(buf24, (s72, 16, 128), (4096, 256, 1), 0)  # alias
            buf23 = reinterpret_tensor(buf24, (s72, 16, 128), (4096, 256, 1), 128)  # alias
            # Unsorted Source Nodes: [], Original ATen: []
            triton_poi_fused_3_xnumel_0 = 4096*s72
            triton_poi_fused_3_xnumel_1 = 2048*s72
            stream0 = get_raw_stream(0)
            triton_poi_fused_3.run(buf16, buf17, arg10_1, arg12_1, arg13_1, buf21, arg11_1, buf18, buf19, buf22, buf23, triton_poi_fused_3_xnumel_0, triton_poi_fused_3_xnumel_1, stream=stream0)
            del arg10_1
            del arg11_1
            del arg12_1
            del arg13_1
            del buf16
            del buf17
            del buf21
            buf27 = empty_strided_cuda((s72, 8192), (8192, 1), torch.bfloat16)
        return (buf24, buf26, buf20, reinterpret_tensor(buf27, (s72, 32, 256), (8192, 256, 1), 0), buf6, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.int32)
    arg1_1 = 512
    arg2_1 = rand_strided((262144, 1344), (1344, 1), device='cuda:0', dtype=torch.int32)
    arg3_1 = rand_strided((262144, 1), (1, 1), device='cuda:0', dtype=torch.bfloat16)
    arg4_1 = rand_strided((), (), device='cuda:0', dtype=torch.bfloat16)
    arg5_1 = rand_strided((5376, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg6_1 = rand_strided((), (), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((336, 32768), (32768, 1), device='cuda:0', dtype=torch.int32)
    arg8_1 = rand_strided((168, 16384), (16384, 1), device='cuda:0', dtype=torch.bfloat16)
    arg9_1 = rand_strided((0, ), (1, ), device='cuda:0', dtype=torch.int32)
    arg10_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg11_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg12_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg13_1 = rand_strided((262144, 256), (256, 1), device='cuda:0', dtype=torch.bfloat16)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
