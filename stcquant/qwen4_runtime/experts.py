"""Routed STC2 bit-plane expert execution and GPU stack helpers."""
import torch

from stcquant import bitplane
from stcquant.triton_kernels import rotate128_quantize_int8, silu_mul_rotate128_quantize_int8
from . import state as _st

def repack_stack_u(stack, shape):
    """In place: B plane -> u plane, header start state -> start window (controller form)."""
    A, B, H = stack
    M, K = shape
    bitplane.repack_u(A, B, H, A.shape[0], K // 128, M)


def bitplane_linear(XP, XS, Xsc, abh_stack, eid, shape, expand=1):
    A, U, H = abh_stack
    M, K = shape
    OFF = _off_tensor(A.shape[0], K // 128, M, XP.device)
    return bitplane.gemv(XP, XS, Xsc, A, U, H, OFF, eid, shape, expand)


def _off_tensor(E, KB, M, device):
    key = (E, KB, M, str(device))
    if key not in _st._OFF_CACHE:
        _st._OFF_CACHE[key] = torch.arange(E, dtype=torch.int32, device=device) * (KB * 4 * M)
    return _st._OFF_CACHE[key]


def expert_linear(x, abh_stack, eid, shape, expand=1):
    """Routed expert linear over work items. x: (N, K) activations; eid: (W,) expert ids.
    With expand > 1, x rows are tokens and item i reads token i // expand."""
    if _st.FUSE['expert_quant'] and _st.LIBEQ is not None and x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[-1] % 128 == 0:
        XP, XS, Xsc = _expert_planes(x.shape[0], x.shape[1])
        s1, s2 = _signs_f32(x.device)
        _st.LIBEQ.launch_fuse2_expert_gateup_quant(
            x.data_ptr(), s1.data_ptr(), s2.data_ptr(), XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(),
            x.shape[0], x.shape[1], torch.cuda.current_stream().cuda_stream)
    else:
        XP, XS, Xsc = rotate128_quantize_int8(x.float(), _st.SIGNS, planes=True)
    return bitplane_linear(XP, XS, Xsc, abh_stack, eid, shape, expand)


def _signs_f32(device):
    """Both RHT sign vectors as contiguous fp32 (the CUDA quantizers need both)."""
    key = str(device)
    if key not in _st._SIGNS_F32:
        _st._SIGNS_F32[key] = tuple(sg.to(device, torch.float32).contiguous() for sg in _st.SIGNS[:2])
    return _st._SIGNS_F32[key]


def _expert_planes(N, K):
    """Plane outputs with the layout of rotate128_quantize_int8(..., planes=True)."""
    KB = K // 128
    dev = torch.device('cuda')
    return (torch.empty((N, KB, 32), dtype=torch.int32, device=dev),
            torch.empty((N, KB), dtype=torch.int32, device=dev),
            torch.empty((N, KB), dtype=torch.float32, device=dev))


def expert_linear_silu(gate, up, abh_stack, eid, shape):
    """Down projection with SwiGLU fused into rotate + quantize + plane emission."""
    if (_st.FUSE['expert_quant'] and _st.LIBEQ is not None and gate.dtype == torch.float32 and up.dtype == torch.float32
            and gate.stride(-1) == 1 and up.stride(-1) == 1 and gate.stride(0) == up.stride(0)
            and gate.shape[-1] % 128 == 0):
        XP, XS, Xsc = _expert_planes(gate.shape[0], gate.shape[1])
        s1, s2 = _signs_f32(gate.device)
        _st.LIBEQ.launch_fuse2_expert_silu_quant(
            gate.data_ptr(), up.data_ptr(), gate.stride(0), s1.data_ptr(), s2.data_ptr(),
            XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), gate.shape[0], gate.shape[1],
            torch.cuda.current_stream().cuda_stream)
    else:
        XP, XS, Xsc = silu_mul_rotate128_quantize_int8(gate, up, _st.SIGNS, planes=True)
    return bitplane_linear(XP, XS, Xsc, abh_stack, eid, shape)


def _is_silu(fn):
    """True for torch silu and module forms (transformers SiLUActivation, nn.SiLU)."""
    return (fn is torch.nn.functional.silu or isinstance(fn, torch.nn.SiLU)
            or type(fn).__name__ in ('SiLUActivation', 'SiLU'))


def make_experts_forward(gu_shape, dn_shape):
    def forward_raw(self, hidden_states, top_k_index, top_k_weights):
        """Routed expert evaluation, slot order. Returns the per-pair down projection in
        float32. Weighting and accumulation happen in the fused MoE epilogue."""
        T, S = top_k_index.shape
        eid = top_k_index.reshape(-1).to(torch.int32).contiguous()
        gu = expert_linear(hidden_states.reshape(-1, hidden_states.shape[-1]),
                           self.gate_up_stack, eid, gu_shape, expand=S)
        gate, up = gu.chunk(2, dim=-1)
        if _is_silu(self.act_fn):
            return expert_linear_silu(gate, up, self.down_stack, eid, dn_shape)
        return expert_linear(self.act_fn(gate) * up, self.down_stack, eid, dn_shape)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        d = forward_raw(self, hidden_states, top_k_index, top_k_weights)
        T, S = top_k_index.shape
        out = torch.zeros((T, hidden_states.shape[-1]), device=hidden_states.device,
                          dtype=hidden_states.dtype)
        tok = torch.arange(T, device=hidden_states.device).repeat_interleave(S)
        out.index_add_(0, tok, (d * top_k_weights.reshape(-1, 1).to(d.dtype)).to(out.dtype))
        return out.view(hidden_states.shape) if hidden_states.dim() > 2 else out
    return forward, forward_raw


def _to_gpu_abh(A, B, H):
    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a)).cuda().view(torch.int32)
    return t(A), t(B), t(H)



def make_f2bp_experts_forward(gu_shape, dn_shape):
    """Routed expert execution using lookup-free F2BP(nu=6, D_c=512) mma.b1 kernels."""
    from stcquant import f2bp_bitplane as _fb

    def forward_raw(self, hidden_states, top_k_index, top_k_weights):
        T, S = top_k_index.shape
        eid = top_k_index.reshape(-1).to(torch.int32).contiguous()
        gu = _fb.routed_linear(
            hidden_states.reshape(-1, hidden_states.shape[-1]),
            self.gate_up_stack, eid, gu_shape, expand=S, chunk_blocks=4,
        )
        gate, up = gu.chunk(2, dim=-1)
        if _is_silu(self.act_fn):
            return _fb.routed_linear_silu(gate, up, self.down_stack, eid, dn_shape, chunk_blocks=4)
        return _fb.routed_linear(self.act_fn(gate) * up, self.down_stack, eid, dn_shape, expand=1, chunk_blocks=4)

    def forward_raw_from_planes(self, XP, XS, Xsc, top_k_index, top_k_weights):
        T, S = top_k_index.shape
        W = T * S
        if T >= 2 and W <= 64:
            eid64 = top_k_index.reshape(-1).contiguous()
            grp = _fb.group_experts(eid64, E=self.gate_up_stack[0].shape[0])
            gu = _fb.routed_linear_grouped_from_planes(
                XP, XS, Xsc, self.gate_up_stack, grp, gu_shape, W=W, expand=S, chunk_blocks=4,
            )
            gate, up = gu.chunk(2, dim=-1)
            if _is_silu(self.act_fn):
                return _fb.routed_linear_silu_grouped(gate, up, self.down_stack, grp, dn_shape, W=W, chunk_blocks=4)
            return _fb.routed_linear(self.act_fn(gate) * up, self.down_stack, eid64.to(torch.int32), dn_shape, expand=1, chunk_blocks=4)
        eid = top_k_index.reshape(-1).to(torch.int32).contiguous()
        gu = _fb.routed_linear_from_planes(
            XP, XS, Xsc, self.gate_up_stack, eid, gu_shape, expand=S, chunk_blocks=4,
        )
        gate, up = gu.chunk(2, dim=-1)
        if _is_silu(self.act_fn):
            return _fb.routed_linear_silu(gate, up, self.down_stack, eid, dn_shape, chunk_blocks=4)
        return _fb.routed_linear(self.act_fn(gate) * up, self.down_stack, eid, dn_shape, expand=1, chunk_blocks=4)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        d = forward_raw(self, hidden_states, top_k_index, top_k_weights)
        T, S = top_k_index.shape
        out = torch.zeros((T, hidden_states.shape[-1]), device=hidden_states.device,
                          dtype=hidden_states.dtype)
        tok = torch.arange(T, device=hidden_states.device).repeat_interleave(S)
        out.index_add_(0, tok, (d * top_k_weights.reshape(-1, 1).to(d.dtype)).to(out.dtype))
        return out.view(hidden_states.shape) if hidden_states.dim() > 2 else out
    forward_raw.from_planes = forward_raw_from_planes
    return forward, forward_raw
