#!/usr/bin/env python3
"""Scout microbenchmark and bitwise oracle for the hyper-connection fusion prototype.

Compares patches/qwen_hyper.cu (old) against patches/Scout_hyper_proto.cu (new)
at the Qwen4 decode shapes (R=256, G=4, Hd=2048, H=8192, 80 gated residuals per
token) over 80 distinct module buffers, so weights stream from HBM as in a token.
"""
import ctypes
import os
import subprocess

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD_SRC = os.path.join(ROOT, 'patches', 'qwen_hyper.cu')
NEW_SRC = os.path.join(ROOT, 'patches', 'Scout_hyper_proto.cu')
OLD_SO = '/tmp/opencode/libScout_hyper_old.so'
NEW_SO = '/tmp/opencode/libScout_hyper_new.so'

R, G, Hd = 256, 4, 2048
K = G * Hd
H = G * Hd
INV_G = 1.0 / G
EPS = 1e-6
MODS = 80


def compile_so(src, so):
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(['nvcc', '-O3', '-shared', '-Xcompiler', '-fPIC',
                        '-gencode', 'arch=compute_86,code=sm_86', src, '-o', so], check=True)


def load():
    compile_so(OLD_SRC, OLD_SO)
    compile_so(NEW_SRC, NEW_SO)
    old = ctypes.CDLL(OLD_SO)
    new = ctypes.CDLL(NEW_SO)
    old.launch_hc_prep_q8n.argtypes = ([ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_float]
                                       + [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3
                                       + [ctypes.c_float, ctypes.c_void_p])
    old.launch_hc_up_q8.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    old.launch_hc_mixed_n.argtypes = ([ctypes.c_void_p] * 3 + [ctypes.c_int] + [ctypes.c_void_p] * 2
                                      + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p])
    for fn in ('launch_Scout_hc_prep2', 'launch_Scout_hc_prep4', 'launch_Scout_hc_prep8',
               'launch_Scout_hc_prep82'):
        getattr(new, fn).argtypes = ([ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_float]
                                     + [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3
                                     + [ctypes.c_float, ctypes.c_void_p])
    new.launch_Scout_hc_up_mixed.argtypes = ([ctypes.c_void_p] * 5 + [ctypes.c_int] * 3
                                             + [ctypes.c_float, ctypes.c_void_p])
    new.launch_Scout_hc_norm.argtypes = ([ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_float]
                                         + [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2
                                         + [ctypes.c_void_p])
    new.launch_Scout_hc_prep_rows.argtypes = ([ctypes.c_void_p] * 7 + [ctypes.c_int] * 3
                                              + [ctypes.c_float, ctypes.c_void_p])
    return old, new


@torch.no_grad()
def main():
    torch.manual_seed(0)
    dev = torch.device('cuda')
    old, new = load()
    a = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev)
    for _ in range(200):
        b = a @ a
    torch.cuda.synchronize()
    del a, b

    def rand_mod():
        return {
            'X': (torch.randn(K, device=dev) * 0.5).to(torch.bfloat16),
            'NW': (1.0 + torch.randn(K, device=dev) * 0.1).to(torch.bfloat16),
            'WD': torch.randint(-127, 128, (R, K), dtype=torch.int8, device=dev).contiguous(),
            'WI': torch.randint(-127, 128, (G, K), dtype=torch.int8, device=dev).contiguous(),
            'WU': torch.randint(-127, 128, (H, R), dtype=torch.int8, device=dev).contiguous(),
            'SD': (0.01 * torch.rand(R, device=dev) + 1e-4).float(),
            'SI': (0.01 * torch.rand(G, device=dev) + 1e-4).float(),
            'SU': (0.01 * torch.rand(H, device=dev) + 1e-4).float(),
            'M': torch.empty(R, dtype=torch.bfloat16, device=dev),
            'INJ': torch.empty(G, dtype=torch.bfloat16, device=dev),
            'RS': torch.empty(G, dtype=torch.float32, device=dev),
            'IW': torch.empty(H, dtype=torch.bfloat16, device=dev),
            'OUT': torch.empty(Hd, dtype=torch.bfloat16, device=dev),
            'HN': torch.empty(K, dtype=torch.bfloat16, device=dev),
            'M2': torch.empty(R, dtype=torch.bfloat16, device=dev),
            'INJ2': torch.empty(G, dtype=torch.bfloat16, device=dev),
            'RS2': torch.empty(G, dtype=torch.float32, device=dev),
            'OUT2': torch.empty(Hd, dtype=torch.bfloat16, device=dev),
        }

    def stream():
        return torch.cuda.current_stream().cuda_stream

    def old_prep(m):
        old.launch_hc_prep_q8n(m['X'].data_ptr(), m['NW'].data_ptr(), 0, EPS, m['RS'].data_ptr(),
                               m['WD'].data_ptr(), m['SD'].data_ptr(), m['WI'].data_ptr(),
                               m['SI'].data_ptr(), m['M'].data_ptr(), m['INJ'].data_ptr(),
                               K, R, G, INV_G, stream())

    def old_up(m):
        old.launch_hc_up_q8(m['M'].data_ptr(), m['WU'].data_ptr(), m['SU'].data_ptr(),
                            m['IW'].data_ptr(), R, H, stream())

    def old_mixed(m):
        old.launch_hc_mixed_n(m['IW'].data_ptr(), m['X'].data_ptr(), m['NW'].data_ptr(), 0,
                              m['RS'].data_ptr(), m['OUT'].data_ptr(), Hd, G, INV_G, stream())

    def new_prep(m, which):
        fn = {2: new.launch_Scout_hc_prep2,
              4: new.launch_Scout_hc_prep4,
              82: new.launch_Scout_hc_prep82,
              8: new.launch_Scout_hc_prep8}[which]
        fn(m['X'].data_ptr(), m['NW'].data_ptr(), 0, EPS, m['WD'].data_ptr(), m['SD'].data_ptr(),
           m['WI'].data_ptr(), m['SI'].data_ptr(), m['M2'].data_ptr(), m['INJ2'].data_ptr(),
           m['HN'].data_ptr(), m['RS2'].data_ptr(), K, R, G, INV_G, stream())

    def new_upmixed(m):
        new.launch_Scout_hc_up_mixed(m['M2'].data_ptr(), m['WU'].data_ptr(), m['SU'].data_ptr(),
                                     m['HN'].data_ptr(), m['OUT2'].data_ptr(), R, Hd, G,
                                     INV_G, stream())

    def new_norm(m):
        new.launch_Scout_hc_norm(m['X'].data_ptr(), m['NW'].data_ptr(), 0, EPS,
                                 m['HN'].data_ptr(), m['RS2'].data_ptr(), Hd, G, stream())

    def new_prep_rows(m):
        new.launch_Scout_hc_prep_rows(m['HN'].data_ptr(), m['WD'].data_ptr(), m['SD'].data_ptr(),
                                      m['WI'].data_ptr(), m['SI'].data_ptr(), m['M2'].data_ptr(),
                                      m['INJ2'].data_ptr(), K, R, G, INV_G, stream())

    mods = [rand_mod() for _ in range(MODS)]
    m0 = mods[0]
    old_prep(m0); old_up(m0); old_mixed(m0)
    torch.cuda.synchronize()
    for which in (2, 4, 8, 82):
        new_prep(m0, which); new_upmixed(m0)
        torch.cuda.synchronize()
        print('prep%d' % which,
              'M', torch.equal(m0['M'], m0['M2']), 'INJ', torch.equal(m0['INJ'], m0['INJ2']),
              'RS', torch.equal(m0['RS'], m0['RS2']), 'OUT', torch.equal(m0['OUT'], m0['OUT2']))
    new_norm(m0); new_prep_rows(m0); new_upmixed(m0)
    torch.cuda.synchronize()
    print('norm+rows', 'M', torch.equal(m0['M'], m0['M2']),
          'INJ', torch.equal(m0['INJ'], m0['INJ2']), 'RS', torch.equal(m0['RS'], m0['RS2']),
          'OUT', torch.equal(m0['OUT'], m0['OUT2']))

    def gtime(body, replays=30):
        for _ in range(3):
            body()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(replays):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / replays

    def body_old_prep():
        for m in mods:
            old_prep(m)

    def body_old_up():
        for m in mods:
            old_prep(m); old_up(m)

    def body_old_all():
        for m in mods:
            old_prep(m); old_up(m); old_mixed(m)

    def body_new(which):
        def run():
            for m in mods:
                new_prep(m, which); new_upmixed(m)
        return run

    def body_new_prep(which):
        def run():
            for m in mods:
                new_prep(m, which)
        return run

    def body_new_upmixed():
        for m in mods:
            new_upmixed(m)

    t_prep = gtime(body_old_prep)
    t_prep_up = gtime(body_old_up)
    t_old = gtime(body_old_all)
    t_new = {w: gtime(body_new(w)) for w in (2, 4, 8, 82)}
    t_np = {w: gtime(body_new_prep(w)) for w in (2, 4, 8, 82)}
    t_nu = gtime(body_new_upmixed)

    def body_norm():
        for m in mods:
            new_norm(m)

    def body_norm_rows():
        for m in mods:
            new_norm(m); new_prep_rows(m)

    def body_norm_seq():
        for m in mods:
            new_norm(m); new_prep_rows(m); new_upmixed(m)

    t_norm = gtime(body_norm)
    t_nr = gtime(body_norm_rows)
    t_nseq = gtime(body_norm_seq)
    print('per-token ms (80 modules): old %.3f (prep %.3f, up %.3f, mixed %.3f)' % (
        t_old, t_prep, t_prep_up - t_prep, t_old - t_prep_up))
    print('new up_mixed %.3f; new total: prep2 %.3f prep4 %.3f prep8 %.3f prep82 %.3f' % (
        t_nu, t_new[2], t_new[4], t_new[8], t_new[82]))
    print('new prep only: prep2 %.3f prep4 %.3f prep8 %.3f prep82 %.3f' % (
        t_np[2], t_np[4], t_np[8], t_np[82]))
    print('new norm %.3f norm+rows %.3f (rows %.3f) norm+rows+upmixed %.3f' % (
        t_norm, t_nr, t_nr - t_norm, t_nseq))


if __name__ == '__main__':
    main()
