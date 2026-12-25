#!/usr/bin/env python3
"""Each Metal kernel against the float CPU reference, on real pack tensors and on synthetic ones.

TOLERANCES were fixed before the first run. They are relative L2 errors:
  gemv       2^-8   half inputs (unit roundoff 2^-11) and 32 half accumulations per 128-column tile
  rht        2^-10  float transform, one final rounding to half
  attention  2^-16  float32 throughout, same BF16 cache on both sides
  head       2^-16  float32 throughout
  rmsnorm    2^-16  float32 throughout
RoPE + KV and argmax must be exact up to float32 / BF16 rounding of the stored value.
RMSNorm cases use RMSNORM_EPS, large enough that a kernel reading a wrong eps fails its tolerance.

  PYTHONCASEOK=1 PYTHONPATH=. python scripts/test_metal_kernels.py --pack-dir <pack>
"""
import argparse
import ctypes
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.cpu_reference import PackReader, ReferenceLinear, load_codebooks  # noqa: E402
from water.targets import get_backend  # noqa: E402
from water.targets.base import Launch  # noqa: E402
from water.targets.metal_synth import (  # noqa: E402
    AttentionShape, GemvShape, gemv_name, rht_name, synthesize_attention, synthesize_decoder, synthesize_gemv, synthesize_rht,
)

TOLERANCES = {"gemv": 2.0 ** -8, "rht": 2.0 ** -10, "attention": 2.0 ** -16, "head": 2.0 ** -16, "rmsnorm": 2.0 ** -16,
              "rope": 2.0 ** -7}
RMSNORM_EPS = 0.5
ATTENTION_SHAPES = tuple(AttentionShape(*s) for s in ((1, 8, 1), (1, 32, 4), (2, 16, 8), (4, 8, 16)))
u32, f32 = ctypes.c_uint32, ctypes.c_float


def rel_l2(got, want) -> float:
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    assert got.shape == want.shape, (got.shape, want.shape)
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


class Bench:
    def __init__(self) -> None:
        self.be = get_backend("metal")
        self.results = []

    def put(self, array):
        if isinstance(array, torch.Tensor):
            if array.dtype == torch.bfloat16:
                array = array.contiguous().view(torch.uint16)
            array = array.contiguous().numpy()
        array = np.ascontiguousarray(array)
        buf = self.be.alloc(array.nbytes)
        self.be.write(buf, array.tobytes())
        return buf

    def get(self, buf, dtype):
        return np.frombuffer(self.be.read(buf), dtype=dtype)

    def run(self, *launches) -> None:
        self.be.capture(launches).replay()
        self.be.synchronize()

    def check(self, kind, name, err) -> None:
        ok = err <= TOLERANCES[kind]
        self.results.append({"kernel": name, "kind": kind, "error": err, "tolerance": TOLERANCES[kind], "pass": ok})
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {err:.3e} (tolerance {TOLERANCES[kind]:.3e})", flush=True)


def test_gemv(b: Bench, pack: PackReader, shapes) -> None:
    books, seen = load_codebooks(), set()
    for name, entry in pack.manifest["quantized"].items():
        if entry["rate"] in seen:
            continue
        seen.add(entry["rate"])
        packed = pack.packed(name)
        ref = ReferenceLinear(packed, books)
        x = torch.randn(ref.K, generator=torch.Generator().manual_seed(1)).half()
        res = torch.randn(ref.N, generator=torch.Generator().manual_seed(2)) * ref.row_scale
        want = (ref.code @ x.float()) * ref.row_scale
        cb = books[ref.rate] if ref.rate in books else np.zeros((1, 2), np.float16)
        args = [b.put(packed["W_packed"]), b.put(cb), b.put(x), b.put(ref.row_scale)]
        for shape in shapes:
            mod = b.be.compile(synthesize_gemv(ref.rate, shape))
            for residual in (False, True):
                y = b.be.alloc(4 * ref.N)
                half_tiles = -(-ref.N // 16)
                b.run(Launch(
                    b.be.kernel(mod, gemv_name(ref.rate, residual)),
                    (*args, y, *([b.put(res)] if residual else []), u32(ref.N), u32(-(-ref.K // 128))),
                    (-(-half_tiles // shape.simdgroups), 1, 1), (32 * shape.simdgroups, 1, 1),
                    shared_bytes=cb.nbytes if shape.codebook_space == "threadgroup" and ref.rate in books else 0,
                ))
                b.check("gemv", f"{gemv_name(ref.rate, residual)} {ref.N}x{ref.K} {shape.codebook_space}/{shape.simdgroups}",
                        rel_l2(b.get(y, np.float32), want + res if residual else want))


def test_rht(b: Bench) -> None:
    from water.rht import get_rht_perm, get_rht_signs, rht_fwd

    g, cpu = torch.Generator().manual_seed(3), torch.device("cpu")
    for block, n_blocks in ((512, 3), (1024, 2), (2048, 1), (2048, 3), (4096, 1)):
        k, seed = block * n_blocks, 100003
        perm = get_rht_perm(k, cpu, seed + 31)[0]
        s1, s2 = get_rht_signs(block, cpu, seed)
        col_inv = torch.rand(k, generator=g) + 0.5
        x, u = torch.randn(k, generator=g) * 3, torch.randn(k, generator=g)
        w = (torch.rand(k, generator=g) + 0.5).bfloat16()
        base = [b.put(perm.int()), b.put(col_inv[perm] * s1.repeat(n_blocks)), b.put(s2 / block)]
        for source in ("plain", "silu_mul") + (("rmsnorm",) if n_blocks == 1 else ()):
            want = {
                "plain": x,
                "silu_mul": torch.nn.functional.silu(x) * u,
                "rmsnorm": x * torch.rsqrt(x.pow(2).mean() + RMSNORM_EPS) * w.float(),
            }[source]
            want = rht_fwd((want * col_inv)[perm], block, seed)
            extra = {"plain": [b.put(x)], "silu_mul": [b.put(x), b.put(u)], "rmsnorm": [b.put(x), b.put(w), f32(RMSNORM_EPS)]}
            out = b.be.alloc(2 * k)
            kernel = b.be.kernel(b.be.compile(synthesize_rht(source, block)), rht_name(source, block))
            b.run(Launch(kernel, (*base, out, *extra[source]), (n_blocks, 1, 1), (block // 16, 1, 1), 4 * block))
            b.check("rht", f"{rht_name(source, block)} x{n_blocks}", rel_l2(b.get(out, np.float16), want))


def test_decoder(b: Bench) -> None:
    g, d, n_h, n_kv, cap = torch.Generator().manual_seed(4), 128, 16, 2, 700
    for shape in ATTENTION_SHAPES:
        attend = b.be.kernel(b.be.compile(synthesize_attention(d, shape)), "attention")
        q = torch.randn(n_h, d, generator=g) * 3
        k, v = (torch.randn(n_kv, cap, d, generator=g).bfloat16() for _ in range(2))
        for n in (1, 7, 33, cap):  # keys attended to
            out = b.be.alloc(4 * n_h * d)
            st = b.put(np.array([n - 1, 0], np.uint32))
            b.run(Launch(attend, (b.put(q), b.put(k), b.put(v), st, out, u32(n_h // n_kv), u32(cap)),
                         (n_h // shape.heads, 1, 1), (32 * shape.simdgroups, 1, 1)))
            kf, vf = (z.double()[:, :n].repeat_interleave(n_h // n_kv, 0) for z in (k, v))
            p = torch.softmax(torch.einsum("hd,htd->ht", q.double(), kf) * d ** -0.5, -1)
            b.check("attention", f"attention {n} keys, {shape.heads}/{shape.simdgroups}/{shape.keys}",
                    rel_l2(b.get(out, np.float32), torch.einsum("ht,htd->hd", p, vf).reshape(-1)))

    mod = b.be.compile(synthesize_decoder(d))
    qkv = torch.randn((n_h + 2 * n_kv) * d, generator=g)
    ang = torch.outer(torch.arange(cap).double(), 1.0 / 5e6 ** (torch.arange(0, d, 2).double() / d))
    q_out, kc, vc = b.be.alloc(4 * n_h * d), b.be.alloc(2 * n_kv * cap * d), b.be.alloc(2 * n_kv * cap * d)
    pos = 511
    b.run(Launch(b.be.kernel(mod, "rope_kv"),
                 (b.put(qkv), b.put(ang.cos().float()), b.put(ang.sin().float()), b.put(np.array([pos, 0], np.uint32)),
                  q_out, kc, vc, u32(n_h), u32(n_kv), u32(cap), u32(0)), (n_h + 2 * n_kv, 1, 1), (d // 2, 1, 1)))
    heads = qkv.view(-1, d).double()
    lo, hi = heads.chunk(2, -1)
    rot = torch.cat([lo * ang[pos].cos() - hi * ang[pos].sin(), hi * ang[pos].cos() + lo * ang[pos].sin()], -1)
    b.check("rope", "rope_kv q", rel_l2(b.get(q_out, np.float32), rot[:n_h].reshape(-1)))
    for name, buf, want in (("k", kc, rot[n_h:n_h + n_kv]), ("v", vc, heads[n_h + n_kv:])):
        got = torch.frombuffer(bytearray(b.be.read(buf)), dtype=torch.bfloat16).view(n_kv, cap, d)
        b.check("rope", f"rope_kv {name}", rel_l2(got[:, pos].double(), want))
        assert int((got != 0).any(-1).sum()) == n_kv, "rope_kv wrote outside its position"

    rows, cols = 4099, 2048
    W, x = torch.randn(rows, cols, generator=g).bfloat16(), torch.randn(cols, generator=g)
    y = b.be.alloc(4 * rows)
    b.run(Launch(b.be.kernel(mod, "head_bf16"), (b.put(W), b.put(x), y, u32(rows), u32(cols // 4)),
                 (-(-rows // 32), 1, 1), (256, 1, 1)))
    b.check("head", "head_bf16", rel_l2(b.get(y, np.float32), W.double() @ x.double()))

    gate, up, y0 = (torch.randn(n, generator=g) * 3 for n in (cols, cols, rows))
    gated, y = b.be.alloc(4 * cols), b.put(y0)
    b.run(Launch(b.be.kernel(mod, "silu_mul"), (b.put(gate), b.put(up), gated), (cols // 32, 1, 1), (32, 1, 1)),
          Launch(b.be.kernel(mod, "dense_add_bf16"), (b.put(W), gated, y, u32(rows), u32(cols // 4)),
                 (-(-rows // 32), 1, 1), (256, 1, 1)))
    want = y0.double() + W.double() @ (torch.nn.functional.silu(gate.double()) * up.double())
    b.check("head", "silu_mul + dense_add_bf16", rel_l2(b.get(y, np.float32), want))

    norm_w, out = (torch.rand(cols, generator=g) + 0.5).bfloat16(), b.be.alloc(4 * cols)
    b.run(Launch(b.be.kernel(mod, "rmsnorm"), (b.put(x), b.put(norm_w), out, u32(cols), f32(RMSNORM_EPS)),
                 (1, 1, 1), (32, 1, 1)))
    want = x.double() * torch.rsqrt(x.double().pow(2).mean() + RMSNORM_EPS) * norm_w.double()
    b.check("rmsnorm", "rmsnorm", rel_l2(b.get(out, np.float32), want))

    logits = np.random.default_rng(5).standard_normal(130560).astype(np.float32)
    for at in ((0,), (130559,), (77777, 90001)):  # the last case is a tie
        z = logits.copy()
        z[list(at)] = 99.0
        zb, part, st, hist = b.put(z), b.be.alloc(4 * 64), b.put(np.array([3, 0], np.uint32)), b.be.alloc(40)
        b.run(Launch(b.be.kernel(mod, "argmax_part"), (zb, part, u32(z.size), u32(64)), (64, 1, 1), (32, 1, 1)),
              Launch(b.be.kernel(mod, "argmax_advance"), (zb, part, st, hist, u32(z.size), u32(64)), (1, 1, 1), (1, 1, 1)))
        assert b.get(st, np.uint32).tolist() == [4, min(at)] and b.get(hist, np.uint32)[3] == min(at)
    print("[ok] argmax, ties to the lowest index")


GROUPS = ("rht", "decoder", "gemv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--only", nargs="+", choices=GROUPS, default=GROUPS, help="groups are independent and may run in parallel")
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args()
    b = Bench()
    if "rht" in args.only:
        test_rht(b)
    if "decoder" in args.only:
        test_decoder(b)
    if "gemv" in args.only:
        test_gemv(b, PackReader(args.pack_dir), [GemvShape(1, "constant"), GemvShape(8, "threadgroup")])
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"device": b.be.arch(), "kernels": b.results}, f, indent=1)
    failed = [r["kernel"] for r in b.results if not r["pass"]]
    if failed:
        raise SystemExit(f"{len(failed)} kernels out of tolerance: {failed}")
    print(f"all {len(b.results)} kernel checks passed")


if __name__ == "__main__":
    main()
