"""The packed GEMM of the matrix units: weights go from the decoder's registers straight into the product.

`matmul2d` accepts its right operand as a cooperative tensor, whose elements live in the registers of the SIMD group's
lanes. On M5 GPUs a lane holds, in every 16-column block, four neighbouring columns of rows r and r + 8. A Water pack
gives a lane rows r and r + 8 too, with column pairs c and c + 4. The two layouts therefore agree after a fixed
renumbering of the lanes, which the kernel reads from the tensor itself, and a fixed column order inside each block,
which the RHT writes (`operand_columns`). Decoded weights never touch memory.
`MetalMuse` runs a decode check at load, because the layout is a property of the device and not of the language.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List

import numpy as np

from water.codecs.emit import CODEC_SPECS, _emit_scalar_sub_lines, _emit_trellis_sub_lines, half_tile_stride, packed_word_offset
from water.targets.metal_prefill_synth import MATRIX_PREAMBLE, TILE_COLS


@dataclass(frozen=True)
class RegisterShape:
    """Launch shape of the register GEMM. The caller picks it from measurements on its device."""

    simdgroups: int  # independent SIMD groups per threadgroup
    half_tiles: int  # 16-row half tiles per SIMD group
    codebook_space: str  # "constant" or "threadgroup"


# MSL expression for the operand column that holds transformed element `at`; see `operand_columns`.
OPERAND_COLUMN = "((at & ~15u) | ((at & 6u) << 1) | ((at & 8u) >> 2) | (at & 1u))"


def operand_columns(width: int) -> np.ndarray:
    """order[c] is the transformed element that operand column c holds."""
    at = np.arange(width)
    order = np.empty(width, np.int64)
    order[(at & ~15) | ((at & 6) << 1) | ((at & 8) >> 2) | (at & 1)] = at
    return order


def operand_element(block: Any, group: int, rows: int, cols: int, transposed: bool) -> str:
    """MSL index of the first of the four elements a lane holds in 16-column block `block` and rows 8 group ... + 7.

    A transposed right operand runs through all its rows before the next block. Otherwise it is cut into 16 x 16 blocks.
    """
    if transposed:
        return f"(({block}) * {rows // 8} + {group}) * 4"
    return f"(({group // 2 * (cols // 16)} + ({block})) * 2 + {group % 2}) * 4"


def synthesize_layout_probe(rows: int, cols: int, transposed: bool) -> str:
    """A kernel that counts register elements that are not where `operand_element` says."""
    desc = f"16, {rows}, {cols}, false, true" if transposed else f"16, {cols}, {rows}, false, false"
    checks = "\n".join(f"        at = w.get_multidimensional_index(ushort({operand_element('b', g, rows, cols, transposed)} + j)); "
                       f"wrong += at[0] != home[0] + b * 16 + j || at[1] != home[1] + {8 * g};" for g in range(rows // 8))
    return MATRIX_PREAMBLE + f"""
kernel void probe_layout(device uint* wrong_out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {{
    constexpr auto desc = matmul2d_descriptor({desc}, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> product;
    auto w = product.get_right_input_cooperative_tensor<half, half, float>();
    auto home = w.get_multidimensional_index(ushort(0));
    auto at = home;
    uint wrong = w.get_capacity() != {rows * cols // 32} || home[0] % 4 != 0 || home[0] >= 16 || home[1] >= 8;
    for (int b = 0; b < {cols // 16}; ++b) for (int j = 0; j < 4; ++j) {{
{checks}
    }}
    uint owners = simd_or(1u << (home[1] * 4 + home[0] / 4));
    wrong = simd_sum(wrong) + uint(owners != 0xffffffffu);
    if (lane == 0u) wrong_out[0] = wrong;
}}
"""


def register_gemm_name(rate: float, tokens: int) -> str:
    return f"gemm_reg_{CODEC_SPECS[rate].tag}_t{tokens}"


def emit_decode(rate: float, store: Callable[[int], List[str]]) -> str:
    """Decode the 64 weights of `lane` from `tile`, calling `store(sub)` once per 16 columns."""
    spec = CODEC_SPECS[rate]
    bits, is_lut = spec.bits_per_pair, spec.codec == "trellis2d"
    lines = [f"uint32_t w_{i} = tile[{packed_word_offset(rate, i, 'lane')}];" for i in range(bits)]
    lines += ["uint32_t prev = 0u;"] if is_lut else []
    for sub in range(8):
        body = (_emit_trellis_sub_lines("w", bits, spec.n_states, sub, "prev", "a") if is_lut
                else _emit_scalar_sub_lines("w", bits, sub, "a"))
        lines += ["{"] + body + store(sub) + ["}"]
    return "\n".join(lines)


def synthesize_register_gemm(rate: float, tokens: int, shape: RegisterShape, tokens_per_product: int = 16) -> str:
    """Half Y[t] = row_scale * (decode(W) @ X[t]) for `tokens` rows of X in operand column order."""
    if tokens % tokens_per_product:
        raise ValueError(f"{tokens} tokens in products of {tokens_per_product}")
    spec, n_ht, n_sg, step = CODEC_SPECS[rate], shape.half_tiles, shape.simdgroups, tokens_per_product
    bits, rows, products = spec.bits_per_pair, 16 * n_ht, tokens // step
    local_cb = spec.codec == "trellis2d" and shape.codebook_space == "threadgroup"
    cb_decl = "    threadgroup uint32_t* s_cb [[threadgroup(0)]],\n" if local_cb else ""
    cb_load = (f"    for (uint i = tid; i < {spec.lut_size}u; i += {32 * n_sg}u) s_cb[i] = cb_src[i];\n"
               "    threadgroup_barrier(mem_flags::mem_threadgroup);") if local_cb else ""
    decode = []
    for h in range(n_ht):
        def store(sub: int) -> List[str]:
            at = 8 * (sub * n_ht + h)
            parts = (("a0", 0), ("a2", 2), ("a1", 4), ("a3", 6))
            return [f"{{ half2 z = as_type<half2>({a}); w[{at + o}] = z.x; w[{at + o + 1}] = z.y; }}" for a, o in parts]
        decode.append(f"""        {{
        uint ht = first + {h}u;
        device const uint32_t* tile = W + (ht >> 1) * p.y * {64 * bits}u + (ht & 1u) * {half_tile_stride(rate)}u + k * {64 * bits}u;
{emit_decode(rate, store)}
        }}""")
    each = range(products)
    decl = "\n".join(f"    auto acc{i} = product.get_destination_cooperative_tensor<A, decltype(w), float>();" for i in each)
    zero = " ".join(f"acc{i}[i] = 0;" for i in each)
    run = "\n".join(f"        {{ A x(X + {i * step}u * width + k * {TILE_COLS}u, extents<int, {TILE_COLS}, {step}>(), stride); "
                    f"product.run(x, w, acc{i}); }}" for i in each)
    write = " ".join(f"Y[({i * step}u + at[1]) * p.x + row] = half(float(acc{i}[i]) * row_scale[row]);" for i in each)
    return MATRIX_PREAMBLE + f"""
kernel void {register_gemm_name(rate, tokens)}(
    device const uint32_t* W [[buffer(0)]], constant uint32_t* {"cb_src" if local_cb else "s_cb"} [[buffer(1)]],
    device half* X [[buffer(2)]], device const float* row_scale [[buffer(3)]], device half* Y [[buffer(4)]],
    constant uint2& p [[buffer(5)]],  // (rows, 128-column tiles)
{cb_decl}    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {{
{cb_load}
    uint first = (group * {n_sg}u + sg) * {n_ht}u;
    if (first * 16u >= p.x) return;
    constexpr auto desc = matmul2d_descriptor({step}, {rows}, {TILE_COLS}, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> product;
    using A = tensor<device half, extents<int, {TILE_COLS}, {step}>, tensor_inline>;
    auto w = product.get_right_input_cooperative_tensor<half, half, float>();
{decl}
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {{ {zero} }}
    auto home = w.get_multidimensional_index(ushort(0));
    const uint lane = home[1] * 4 + home[0] / 4, width = p.y * {TILE_COLS}u;  // the pack's lane that fills these registers
    array<int, 2> stride = {{1, int(width)}};
    for (uint k = 0; k < p.y; ++k) {{
{chr(10).join(decode)}
{run}
    }}
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {{
        if (!acc0.is_valid_element(i)) continue;
        auto at = acc0.get_multidimensional_index(i);
        uint row = first * 16u + at[0];
        if (row < p.x) {{ {write} }}
    }}
}}
"""
