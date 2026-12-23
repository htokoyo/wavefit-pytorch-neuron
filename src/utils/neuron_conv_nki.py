"""
Conv1d on Trainium through the NKI conv1d kernel of nkilib (stride 1, groups 1).

The forward and the input gradient both run the kernel: for a stride-1 convolution,
the input gradient is again a convolution of the output gradient, with the filter taps
reversed, input and output channels swapped and padding `dilation * (K - 1) - padding`.
The weight gradient runs the NKI kernel in utils.nki_conv1d_wgrad for up to 6 taps (else the
compiler, as one matmul per tap); the bias gradient is a sum.

Used on Neuron unless WAVEFIT_CONV_NKI=0 (see utils.neuron_compat.conv1d_forward). Inputs are
cast to the autocast dtype (or the weight dtype outside autocast), as conv1d_matmul does.
The kernels are launched on all physical cores of the logical NeuronCore
(NEURON_LOGICAL_NC_CONFIG: 2 on Trainium2 by default, 1 gives one NeuronCore per physical core).
"""

import os

import torch

_OP = None


def _lnc() -> int:
    return int(os.environ.get('NEURON_LOGICAL_NC_CONFIG', '2'))


def _kernel():
    from nkilib.experimental.conv.conv1d import conv1d
    return conv1d


def _wgrad_nki(K: int) -> bool:
    """The NKI weight-gradient kernel keeps one PSUM bank per tap; up to 6 taps (of 8 banks)."""
    from utils.nki_conv1d_wgrad import MAX_TAPS
    return K <= MAX_TAPS


# Largest C_in x C_out of one program of the nkilib kernel verified on trn2 (1024 x 512: a
# 1024-channel discriminator conv at LNC=2, split over 2 programs). With one program per core
# (LNC=1) the same conv ran out of SBUF (NCC_INKI016), so larger calls are split along C_out.
MAX_CIN_COUT_PER_PROGRAM = 1024 * 512


def _cout_chunks(c_in: int, c_out: int) -> list[tuple[int, int]]:
    """Output-channel ranges of the kernel calls for one convolution (one range when it fits)."""
    per_call = max(64, MAX_CIN_COUT_PER_PROGRAM // max(c_in, 1)) * (_lnc() if c_out >= 64 else 1)
    if c_out <= per_call:
        return [(0, c_out)]
    return [(c0, min(c0 + per_call, c_out)) for c0 in range(0, c_out, per_call)]


def _conv_calls(x, wT, b, padding: int, dilation: int, wgrad_nki: bool):
    """The NKI conv op over the output-channel chunks of _cout_chunks, concatenated."""
    chunks = _cout_chunks(wT.shape[1], wT.shape[2])
    if len(chunks) == 1:
        return op()(x, wT, b, padding, dilation, wgrad_nki)
    return torch.cat([op()(x, wT[..., c0:c1].contiguous(), b[c0:c1] if b is not None else None,
                           padding, dilation, wgrad_nki) for c0, c1 in chunks], dim=1)


def _build_op():
    import torch_neuronx

    def fake(x, wT, b, padding, dilation, wgrad_nki):
        K, _, Co = wT.shape
        L_out = x.shape[-1] + 2 * padding - dilation * (K - 1)
        return x.new_empty(x.shape[0], Co, L_out)

    @torch_neuronx.nki_op("wavefit::conv1d_nki", mutates_args={}, fake_fn=fake)
    def conv1d_nki(x: torch.Tensor, wT: torch.Tensor, b: torch.Tensor | None,
                   padding: int, dilation: int, wgrad_nki: bool) -> torch.Tensor:
        """x [N, Cin, L], wT [K, Cin, Cout], b [Cout] or None -> [N, Cout, L_out] (same dtype).
        wgrad_nki: the weight gradient may use the NKI kernel (else the compiler's matmuls)."""
        if wT.shape[2] >= 64:   # split the output channels between the physical cores
            return _kernel()[_lnc()](x, wT, b, stride=1, padding=(padding, padding), dilation=dilation,
                                     lnc_shard=True)
        return _kernel()(x, wT, b, stride=1, padding=(padding, padding), dilation=dilation)

    def fake_wgrad(x, gy, K, padding, dilation):
        return x.new_empty(_lnc(), K, x.shape[1], gy.shape[1], dtype=torch.float32)

    @torch_neuronx.nki_op("wavefit::conv1d_wgrad_nki", mutates_args={}, fake_fn=fake_wgrad)
    def conv1d_wgrad_nki(x: torch.Tensor, gy: torch.Tensor, K: int, padding: int,
                         dilation: int) -> torch.Tensor:
        """Per-program partial weight gradients [n_programs, K, Cin, Cout] (float32)."""
        from utils.nki_conv1d_wgrad import conv1d_wgrad
        return conv1d_wgrad[_lnc()](x, gy, K, padding, dilation)

    def setup_context(ctx, inputs, output):
        x, wT, b, padding, dilation, wgrad_nki = inputs
        ctx.save_for_backward(x, wT)
        ctx.padding, ctx.dilation, ctx.has_bias = padding, dilation, b is not None
        ctx.wgrad_nki = wgrad_nki

    def backward(ctx, gy):
        x, wT = ctx.saved_tensors
        p, d = ctx.padding, ctx.dilation
        K = wT.shape[0]
        gy = gy.to(x.dtype).contiguous()
        # input gradient: conv of gy with the reversed taps, [K, Cout, Cin]
        gx = None
        if ctx.needs_input_grad[0]:
            rev = torch.arange(K - 1, -1, -1, device=wT.device)
            w_rev = wT.index_select(0, rev).transpose(1, 2).contiguous()   # [K, Cout, Cin], taps reversed
            gx = _conv_calls(gy, w_rev, None, d * (K - 1) - p, d, False)
        # weight gradient: gwT[k, ci, co] = sum_{n,l} xpad[n, ci, l + k*d] * gy[n, co, l]
        gw = None
        if ctx.needs_input_grad[1]:
            if ctx.wgrad_nki and _wgrad_nki(K):
                gw = conv1d_wgrad_nki(x, gy, K, p, d).sum(0)
            else:
                L_out = gy.shape[-1]
                if p > 0:
                    z = x.new_zeros(x.shape[0], x.shape[1], p)
                    xp = torch.cat([z, x, z], dim=-1)
                else:
                    xp = x
                gw = torch.stack([torch.einsum('nil,nol->io', xp[..., k * d:k * d + L_out], gy)
                                  for k in range(K)])
            gw = gw.to(wT.dtype)
        gb = gy.float().sum(dim=(0, 2)).to(x.dtype) if ctx.has_bias else None
        return gx, gw, gb, None, None, None

    conv1d_nki.register_autograd(backward, setup_context=setup_context)
    return conv1d_nki


def op():
    global _OP
    if _OP is None:
        _OP = _build_op()
    return _OP


def supported(module) -> bool:
    """Convolutions that take the NKI path: stride 1, groups 1, zero padding, K > 1, and either
    at least 64 input and output channels or a single input or output channel. Narrower layers (32
    channels in WaveFit) measured slower with the kernel than with conv1d_matmul on trn2."""
    if isinstance(module.padding, str) or module.padding_mode != 'zeros':
        return False
    if module.stride[0] != 1 or module.groups != 1 or module.kernel_size[0] == 1:
        return False
    ci, co = module.in_channels, module.out_channels
    return min(ci, co) >= 64 or ci == 1 or co == 1


# Output channels of one merged (block-diagonal dense) convolution on the polyphase path.
MAX_MERGED_COUT = 1024


def max_cin() -> int:
    """Input channels per call of the nkilib conv1d kernel on the polyphase path (discriminator).
    Fastest measured: 1280 at LNC=2 (512 is 3.5x slower), 256 at LNC=1 (512 and 128 slower).
    4096 at LNC=2 and 1024 at LNC=1 gave wrong results."""
    return 1280 if _lnc() >= 2 else 256


def polyphase_merge(module) -> int:
    """Groups merged into one block-diagonal dense convolution on the polyphase path.

    The extra FLOPs of the dense form are this merge factor (not the number of groups), so
    groups are merged up to MAX_MERGED_COUT output channels and max_cin() stride-1 input channels
    (fewer, wider calls measured faster on trn2 than 128-channel super-groups)."""
    s, g = module.stride[0], module.groups
    ci_g, co_g = module.in_channels // g, module.out_channels // g
    cap = MAX_MERGED_COUT
    m = 1
    while g % (m * 2) == 0 and co_g * m * 2 <= max(cap, co_g) and ci_g * s * m * 2 <= max_cin():
        m *= 2
    return m


def supported_polyphase(module) -> bool:
    """Strided convolutions that run as stride-1 NKI convs over the input phases
    (utils.neuron_compat.conv1d_polyphase): dilation 1, zero padding, at least 64 channels on
    both sides of each stride-1 form and at most max_cin() inputs.

    Ungrouped convolutions take it with fewer than 64 input channels (the first generator
    DBlock); grouped ones (the discriminator), as block-diagonal dense convolutions over
    merged groups."""
    if isinstance(module.padding, str) or module.padding_mode != 'zeros':
        return False
    s = module.stride[0]
    if s == 1 or module.dilation[0] != 1:
        return False
    if module.groups == 1 and module.in_channels >= 64:
        return False   # conv1d_matmul measured faster for the wider generator DBlocks (128 to 256 channels)
    m = polyphase_merge(module)
    ci = module.in_channels // module.groups * m * s
    co = module.out_channels // module.groups * m
    return min(ci, co) >= 64 and ci <= max_cin()


def conv1d_nki(x, weight, bias, padding: int, dilation: int, wgrad_nki: bool = True):
    """F.conv1d(x, weight, bias, padding=padding, dilation=dilation) for stride 1 / groups 1.
    wgrad_nki=False leaves the weight gradient to the compiler (the polyphase path: the NKI
    weight-gradient kernel there failed to compile, NCC_IIIT901, when the block input needs
    no gradient)."""
    dt = torch.get_autocast_dtype('neuron') if torch.is_autocast_enabled('neuron') else weight.dtype
    with torch.autocast('neuron', enabled=False):
        wT = weight.to(dt).permute(2, 1, 0).contiguous()
        b = bias.to(dt) if bias is not None else None
        return _conv_calls(x.to(dt).contiguous(), wT, b, int(padding), int(dilation), bool(wgrad_nki))


def conv1d_nki_wT(x, wT, bias, padding: int, dilation: int):
    """The NKI conv with filters already in kernel layout [K, Cin, Cout], in the dtype of x."""
    with torch.autocast('neuron', enabled=False):
        b = bias.to(x.dtype) if bias is not None else None
        return _conv_calls(x.contiguous(), wT.to(x.dtype).contiguous(), b, int(padding), int(dilation), True)
