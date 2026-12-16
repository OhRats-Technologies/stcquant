"""Shared runtime state, environment flags, and CUDA patch library loaders for Qwen4-35B-A3B."""
import ctypes
import os
import re
import subprocess

from stcquant import bitplane
from stcquant.fused_attention import STCQuantTurboCodec

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

SIGNS = None
LIBE = None
LIBR = None
LIBROUT = None
LIBH = None
LIBMA = None
LIBD = None
LIBS = None
LIBG = None
LIBA = None
LIBAP = None
LIBEQ = None
LIBME = None
LIBHS = None
LIBF3 = None
LIBHTC = None
LIBAV = None
_MOE_STREAM = None

CODEC128 = None
ENG_HS = ENG_HT = ENG_MAGS = None
_OFF_CACHE = {}
_SIGNS_F32 = {}
_MASK_MEMO = {'key': None, 'mask': None}

ROUTER_FUSED = os.environ.get('ROUTER_FUSED', '1') == '1'
ROUTER_CHECK = [] if os.environ.get('ROUTER_CHECK') else None
INJECT_CHECK = bool(os.environ.get('INJECT_CHECK'))
DENSE_INT8 = re.compile(
    r'(^|\.)(lm_head|in_proj_\w+|q_proj|k_proj|v_proj|o_proj|out_proj)$'
    r'|shared_expert\.(gate_proj|up_proj|down_proj)$'
)
LMHEAD_CELLS = os.environ.get('LMHEAD_CELLS')   # "K:P:CAP"; unset = full int8 lm_head
HC_NORM_FUSED = os.environ.get('HC_NORM_FUSED', '1') == '1'
FUSE = {
    k: os.environ.get('FUSE_' + k.upper(), '0' if k in ('hyper_tc', 'attn_maskless') else '1') == '1'
    for k in ('attn_pre', 'expert_quant', 'moe_epilogue', 'hyper_split',
              'inject_norm', 'moe_2stream', 'gdn_count', 'hyper_tc', 'attn_maskless')
}
ENGRAM_HOT = os.environ.get('ENGRAM_HOT')       # sorted int32 hot row ids; unset = all resident
QSA_FAST = {'enabled': False, 'check': bool(os.environ.get('QSA_CHECK'))}


def _nvcc_bin():
    for cand in ('/opt/cuda/bin/nvcc', '/usr/local/cuda/bin/nvcc', 'nvcc'):
        if cand == 'nvcc' or os.path.exists(cand):
            return cand
    return 'nvcc'


def _build_lib(name, cache_dir=None):
    src = os.path.join(REPO_ROOT, 'patches', name + '.cu')
    cdir = os.path.expanduser(cache_dir or '~/.cache/stcquant')
    os.makedirs(cdir, exist_ok=True)
    so = os.path.join(cdir, f'lib{name}.so')
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run([_nvcc_bin(), '-O3', '-shared', '-Xcompiler', '-fPIC',
                        '-gencode', 'arch=compute_86,code=sm_86', src, '-o', so], check=True)
    return ctypes.CDLL(so)


def load_swar_lib():
    global LIBE, LIBR, LIBROUT, LIBH, LIBMA, CODEC128, ENG_HS, ENG_HT, ENG_MAGS
    cdir = '~/.cache/stc2_swar'
    bitplane.lib()
    CODEC128 = STCQuantTurboCodec(D=128, device='cuda')

    LIBE = _build_lib('qwen_engram_lookup', cdir)
    LIBE.launch_engram_lookup.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int, ctypes.c_void_p]
    ENG_HS = CODEC128.hom_s8_t.cuda().contiguous()
    ENG_HT = CODEC128.hom_t8_t.cuda().contiguous()
    ENG_MAGS = CODEC128.mags_t.float().cuda().contiguous()

    LIBR = _build_lib('qwen_rmsnorm', cdir)
    LIBR.launch_qwen_rmsnorm.argtypes = (
        [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
    )
    LIBR.launch_qwen_rmsnorm_gated.argtypes = (
        [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
    )

    LIBROUT = _build_lib('qwen_router', cdir)
    LIBROUT.launch_qwen_router_top8.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    LIBROUT.launch_qwen_router_fused.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]

    LIBH = _build_lib('qwen_hyper', cdir)
    LIBH.launch_hc_prep.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
    LIBH.launch_hc_up.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    LIBH.launch_hc_mixed.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]
    LIBH.launch_hc_apply.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    LIBH.launch_hc_inject.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    LIBH.launch_hc_prep_q8.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
    LIBH.launch_hc_up_q8.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    LIBH.launch_hc_prep_q8n.argtypes = (
        [ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_float]
        + [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
    )
    LIBH.launch_hc_mixed_n.argtypes = (
        [ctypes.c_void_p] * 3 + [ctypes.c_int] + [ctypes.c_void_p] * 2
        + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]
    )

    LIBMA = _build_lib('qwen_moe_accum', cdir)
    LIBMA.launch_moe_accum_shared.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
