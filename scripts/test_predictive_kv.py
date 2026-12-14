"""Check GCV against explicit fitted values and fused decode against packed SDPA."""

import torch
import torch.nn.functional as F

from stcquant import STCQuantTurboCodec
from stcquant.conformal import apply_transform
from stcquant.predictive_kv import PredictiveKernel, basis, coefficients
from stcquant.query_kv import _decode, _indices, _rotate


def check_rank():
    # Use an SVD of the design, independent of the dual Gram eigensolver.
    for m in (4, 8, 16):
        x = torch.randn(m, 2, 8, 128)
        z = F.normalize(x, dim=-1).flatten(1).double()
        u, _, _ = torch.linalg.svd(z - z.mean(0), full_matrices=False)
        for r in (0, m // 2, m - 2):
            y = torch.randn(m, 2048, dtype=torch.double)
            y += 10 * u[:, :r] @ torch.randn(r, 2048, dtype=y.dtype)
            y = y.float().double()
            scores = []
            for j in range(m - 1):
                fit = y.mean(0) + u[:, :j] @ (u[:, :j].T @ (y - y.mean(0)))
                scores.append((y - fit).square().sum() / (m - 1 - j) ** 2)
            selected = basis(x, y.float().view_as(x), True)[2]
            assert selected == torch.stack(scores).argmin()
        assert basis(torch.zeros_like(x), x, True)[2] == 0
    print("GCV: 9 explicit SVD comparisons and 3 null designs passed")


def check_kernel():
    codec = STCQuantTurboCodec(D=128, nu=4, device="cuda")
    kernel = PredictiveKernel(codec)
    worst = 0
    for n, count in ((17, 1), (129, 7), (2048, 11), (2049, 16)):
        x = torch.randn(n, 2, 8, 128, device="cuda", dtype=torch.bfloat16)
        previous = torch.randn_like(x)
        a = x[:16].clone()
        q = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
        angle = torch.randn(n, 64, device="cuda").repeat(1, 2).bfloat16()
        c, s = angle.cos(), angle.sin()
        w = coefficients(basis(previous[:16], a, False), previous[16:])
        for weights in (None, w):
            records, decoded = kernel.encode(x[16:], a, weights, count)
            mask = records[:, 0].long() | (records[:, 1].long() << 8)
            data = records[:, 2:].reshape(n - 16, 16 + count, 35)
            # Use the existing feedback recurrence, not the CUDA delay transform.
            codes = _decode(codec, data)
            residual = codes[:, :16].scatter_add(
                1, _indices(mask, count)[..., None].expand(-1, -1, 128), codes[:, 16:]
            )
            reconstructed = apply_transform(residual.view_as(decoded))
            if weights is not None:
                reconstructed += (weights.float() @ a.flatten(1).float()).view_as(decoded)
            assert torch.equal(reconstructed.bfloat16(), decoded)
            kv = torch.cat([a, decoded])
            key = _rotate(kv[:, 0], c, s)
            expected = F.scaled_dot_product_attention(
                q[:, None], key.transpose(0, 1), kv[:, 1].transpose(0, 1), enable_gqa=True
            )[:, 0]
            actual = kernel.attend(q, a, records, weights, c, s)
            rel = float((actual.float() - expected.float()).norm() / expected.float().norm())
            assert rel < torch.finfo(torch.bfloat16).eps, rel
            worst = max(worst, rel)
    print(f"8 packed attention cases: exact reconstructed rows, max relative SDPA error {worst:.6g}")


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    check_rank()
    check_kernel()
