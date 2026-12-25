#!/usr/bin/env python3
"""Prompt processing on Metal against the float CPU reference: each kernel, then whole prompts.

TOLERANCES are relative L2 errors, taken from the single-token kernels of the same precision:
  gemm       2^-8   half inputs, like `gemv`
  rht        2^-10  float transform, one final rounding to half
  attention  2^-8   half queries and softmax weights
  rope       2^-7   half or BF16 outputs
  dense      2^-16  float32 inputs and sums
Whole prompts use the limits of `water/targets/metal_parity.py` against the CPU logits. The cache is filled with a
large value first: a prefill that writes nothing would otherwise pass on what an earlier run left behind. It is
finite because attention reads whole key blocks and gives the unused rows a weight of zero.

  PYTHONPATH=. python tests/test_metal_prefill.py --pack-dir <pack> [--reference reference_256.npy]
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import test_metal_kernels as single  # noqa: E402
from scripts.bench.metal import eval_ids  # noqa: E402
from test_metal_kernels import RMSNORM_EPS, Bench, f32, rel_l2, u32  # noqa: E402
from water.codecs.cpu_reference import PackReader, ReferenceLinear, load_codebooks  # noqa: E402
from water.targets.base import Launch  # noqa: E402
from water.targets.metal_prefill_synth import (  # noqa: E402
    ATTENTION_TOKENS, KEY_BLOCK, TILE_ROWS, GemmShape, gemm_name, synthesize_gemm, synthesize_prefill,
)
from water.targets.metal_synth import rht_name, synthesize_rht  # noqa: E402

single.TOLERANCES = {"gemm": 2.0 ** -8, "rht": 2.0 ** -10, "attention": 2.0 ** -8, "rope": 2.0 ** -7, "dense": 2.0 ** -16}
TOKENS = 96  # not a multiple of a full threadgroup, so partly filled groups are covered
POISON_BF16 = 0x461C  # 9984.0


def half(b: Bench, buf, shape):
    return b.get(buf, np.float16).reshape(shape)


def test_gemm(b: Bench, pack: PackReader) -> None:
    books, seen, gen = load_codebooks(), set(), torch.Generator().manual_seed(1)
    for name, entry in pack.manifest["quantized"].items():
        if entry["rate"] in seen:
            continue
        seen.add(entry["rate"])
        packed = pack.packed(name)
        ref = ReferenceLinear(packed, books)
        x, res = torch.randn(TOKENS, ref.K, generator=gen).half(), torch.randn(TOKENS, ref.N, generator=gen) * ref.row_scale
        want = (x.float() @ ref.code.T) * ref.row_scale
        args = [b.put(packed["W_packed"]), b.put(books.get(ref.rate, np.zeros((1, 2), np.float16))), b.put(x), b.put(ref.row_scale)]
        for shape in (GemmShape(4, 16), GemmShape(8, 32)):
            mod = b.be.compile(synthesize_gemm(ref.rate, shape))
            for residual in (False, True):
                y = b.put(res) if residual else b.be.alloc(2 * TOKENS * ref.N)
                b.run(Launch(b.be.kernel(mod, gemm_name(ref.rate, residual)),
                             (*args, y, u32(ref.N), u32(-(-ref.K // 128)), u32(TOKENS)),
                             (-(-TOKENS // shape.group_tokens), -(-ref.N // TILE_ROWS), 1), (32 * shape.simdgroups, 1, 1)))
                got = b.get(y, np.float32 if residual else np.float16)
                b.check("gemm", f"{gemm_name(ref.rate, residual)} {ref.N}x{ref.K} {shape.simdgroups}/{shape.tokens}",
                        rel_l2(got, (want + res if residual else want).reshape(-1)))


def test_rht(b: Bench) -> None:
    from water.codecs.rht import get_rht_perm, get_rht_signs, rht_fwd

    g, cpu, t = torch.Generator().manual_seed(3), torch.device("cpu"), 5
    for block, blocks in ((512, 3), (1024, 2), (2048, 1), (2048, 3), (4096, 1), (8192, 1)):
        k, seed = block * blocks, 100003
        perm = get_rht_perm(k, cpu, seed + 31)[0]
        s1, s2 = get_rht_signs(block, cpu, seed)
        base = [b.put(perm.int()), b.put(s1.repeat(blocks)), b.put(s2 / block)]
        x, w = torch.randn(t, k, generator=g) * 3, (torch.rand(k, generator=g) + 0.5).bfloat16()
        gate, up = x.half(), torch.randn(t, k, generator=g).half()
        cases = {"plain": (x, [b.put(x)]),
                 "silu_mul": (torch.nn.functional.silu(gate.float()) * up.float(), [b.put(gate), b.put(up)])}
        if blocks == 1:
            cases["rmsnorm"] = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMSNORM_EPS) * w.float(),
                                [b.put(x), b.put(w), f32(RMSNORM_EPS)])
        for source, (value, extra) in cases.items():
            out = b.be.alloc(2 * t * k)
            kernel = b.be.kernel(b.be.compile(synthesize_rht(source, block, blocks)), rht_name(source, block))
            b.run(Launch(kernel, (*base, out, *extra), (t * blocks, 1, 1), (block // 16, 1, 1), 4 * block))
            want = rht_fwd(value[:, perm].contiguous(), block, seed)
            b.check("rht", f"batched {rht_name(source, block)} x{blocks}", rel_l2(half(b, out, (t, k)), want))


def test_layer_kernels(b: Bench) -> None:
    g, d, n_h, n_kv, cap, t = torch.Generator().manual_seed(4), 128, 16, 2, 11 * KEY_BLOCK, 2 * ATTENTION_TOKENS
    mod = b.be.compile(synthesize_prefill(d))
    q = (torch.randn(n_h, t, d, generator=g) * 3).half()
    k, v = (torch.randn(n_kv, cap, d, generator=g).bfloat16() for _ in range(2))
    for pos in (0, 1, 63, 601, cap - t):
        out, state = b.be.alloc(4 * t * n_h * d), b.put(np.array([pos, 0], np.uint32))
        b.run(Launch(b.be.kernel(mod, "attention_batch"),
                     (b.put(q), b.put(k), b.put(v), state, out, u32(n_h), u32(n_h // n_kv), u32(cap), u32(t)),
                     (n_h, t // ATTENTION_TOKENS, 1), (32, 1, 1)))
        kf, vf = (z.double().repeat_interleave(n_h // n_kv, 0) for z in (k, v))
        hidden = torch.arange(cap)[None] > torch.arange(pos, pos + t)[:, None]
        score = (torch.einsum("htd,hkd->htk", q.double(), kf) * d ** -0.5).masked_fill(hidden, -torch.inf)
        want = (torch.softmax(score, -1) @ vf).transpose(0, 1).reshape(-1)
        b.check("attention", f"attention_batch at {pos}", rel_l2(b.get(out, np.float32), want))

    pos, heads = 37, {"q": n_h, "k": n_kv, "v": n_kv}
    src = {name: torch.randn(t, n, d, generator=g).half() for name, n in heads.items()}
    ang = torch.outer(torch.arange(cap).double(), 1.0 / 5e6 ** (torch.arange(0, d, 2).double() / d))
    q_out, kc, vc = b.be.alloc(2 * n_h * t * d), b.be.alloc(2 * n_kv * cap * d), b.be.alloc(2 * n_kv * cap * d)
    b.run(Launch(b.be.kernel(mod, "rope_kv_batch"),
                 (*(b.put(src[n]) for n in "qkv"), b.put(ang.cos().float()), b.put(ang.sin().float()),
                  b.put(np.array([pos, 0], np.uint32)), q_out, kc, vc, u32(n_h), u32(n_kv), u32(cap), u32(t)),
                 (n_h + 2 * n_kv, t, 1), (d // 2, 1, 1)))

    def rotate(x):
        lo, hi = x.double().chunk(2, -1)
        c, s = ang[pos:pos + t, None].cos(), ang[pos:pos + t, None].sin()
        return torch.cat([lo * c - hi * s, hi * c + lo * s], -1).transpose(0, 1)

    b.check("rope", "rope_kv_batch q", rel_l2(half(b, q_out, (n_h, t, d)), rotate(src["q"])))
    for name, buf, want in (("k", kc, rotate(src["k"])), ("v", vc, src["v"].double().transpose(0, 1))):
        got = torch.frombuffer(bytearray(b.be.read(buf)), dtype=torch.bfloat16).view(n_kv, cap, d)
        b.check("rope", f"rope_kv_batch {name}", rel_l2(got[:, pos:pos + t].double(), want))
        assert int((got != 0).any(-1).sum()) == n_kv * t, "rope_kv_batch wrote outside its positions"

    rows, cols = 2048 + 7, 1024
    W, y0 = torch.randn(rows, cols, generator=g).bfloat16(), torch.randn(t, rows, generator=g)
    gate, up = (torch.randn(t, cols, generator=g).half() for _ in range(2))
    gated, y = b.be.alloc(4 * t * cols), b.put(y0)
    b.run(Launch(b.be.kernel(mod, "silu_mul_batch"), (b.put(gate), b.put(up), gated), (t * cols // 32, 1, 1), (32, 1, 1)),
          Launch(b.be.kernel(mod, "dense_add_batch"), (b.put(W), gated, y, u32(rows), u32(cols), u32(t)),
                 (t // 32, -(-rows // TILE_ROWS), 1), (32, 1, 1)))
    want = y0.double() + (torch.nn.functional.silu(gate.double()) * up.double()) @ W.double().T
    b.check("dense", "silu_mul_batch + dense_add_batch", rel_l2(b.get(y, np.float32), want.reshape(-1)))

    table, ids = torch.randn(50, 2048, generator=g).bfloat16(), torch.randint(0, 50, (cap,), generator=g)
    h = b.be.alloc(4 * t * 2048)
    b.run(Launch(b.be.kernel(mod, "embed_tokens"),
                 (b.put(table), b.put(np.array([pos, 0], np.uint32)), b.put(ids.int()), h, u32(2048)), (64, t, 1), (32, 1, 1)))
    assert np.array_equal(b.get(h, np.float32), table[ids[pos:pos + t]].float().reshape(-1).numpy())
    print("[ok] embed_tokens is exact")


def test_prompts(b: Bench, pack_dir: str, reference: str) -> None:
    """Logits after a prefill: against the CPU where it covers the position, else against one-by-one decoding."""
    from water.metal.decoder import MetalDecoder
    from water.targets.metal_bench import load_tuning, tuning_path
    from water.targets.metal_parity import compare_logits

    cap = 800
    dec, ids = MetalDecoder(pack_dir, cap, load_tuning(tuning_path(b.be.arch())), fuse=False), eval_ids(pack_dir, cap)
    caches = [c for layer in dec.layers for c in (layer.k_cache, layer.v_cache)]

    def poison() -> None:
        for cache in caches:
            dec.be.write(cache, np.full(cache.nbytes // 2, POISON_BF16, np.uint16))

    def check(label: str, chunks, want, first: int) -> None:
        poison()
        pos = 0
        for n in chunks:
            dec.prefill(ids[pos:pos + n], pos)
            pos += n
        assert pos == first
        result = compare_logits((row, dec.step(ids[first + i], first + i).copy()) for i, row in enumerate(want))
        b.results.append({"kernel": label, "kind": "prompt", **result})
        print(f"[{'ok' if result['pass'] else 'FAIL'}] {label}: KL {result['mean_kl_nats']:.1e}, "
              f"relative L2 {result['mean_rel_l2']:.4f}, top-1 {result['top1_agreement']:.3f}", flush=True)

    if reference:
        ref = np.load(reference, mmap_mode="r")
        for chunks in ((1,), (31,), (33,), (200,), (77, 1, 122)):
            first = sum(chunks)
            check(f"prompt {'+'.join(map(str, chunks))} against the CPU", chunks, ref[first:first + 16], first)
    poison()
    for pos in range(cap):
        row = dec.step(ids[pos], pos)
        if pos == cap - 8:
            tail = []
        if pos >= cap - 8:
            tail.append(row.copy())
    check("prompt 792 of an 800-token cache against decoding", (cap - 8,), tail, cap - 8)


GROUPS = ("gemm", "rht", "layer", "prompts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--reference", help="CPU logits of this pack from `scripts/bench/metal.py --reference`")
    ap.add_argument("--only", nargs="+", choices=GROUPS, default=GROUPS)
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args()
    b = Bench()
    if "gemm" in args.only:
        test_gemm(b, PackReader(args.pack_dir))
    if "rht" in args.only:
        test_rht(b)
    if "layer" in args.only:
        test_layer_kernels(b)
    if "prompts" in args.only:
        test_prompts(b, args.pack_dir, args.reference)
    if args.json:
        import json

        with open(args.json, "w") as f:
            json.dump({"device": b.be.arch(), "checks": b.results}, f, indent=1)
    failed = [r["kernel"] for r in b.results if not r["pass"]]
    if failed:
        raise SystemExit(f"{len(failed)} checks out of tolerance: {failed}")
    print(f"all {len(b.results)} prefill checks passed")


if __name__ == "__main__":
    main()
