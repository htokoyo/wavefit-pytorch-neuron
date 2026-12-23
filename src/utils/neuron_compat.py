"""
Helpers for running WaveFit on AWS Trainium (the Neuron backend of PyTorch).

Every replacement here computes the same function as the code it replaces
(checked against the original implementation in tests/test_neuron_compat.py),
and is used only when the tensors live on a Neuron device. Other backends keep the
upstream code path; the CPU tests force the Neuron path with WAVEFIT_REAL_STFT,
WAVEFIT_UPSAMPLE_RESHAPE and WAVEFIT_CONV_MATMUL.

- real_stft_power: power spectrogram of torch.stft(center=True, reflect pad)
  written with slices, concatenation and one matmul (the Neuron compiler has
  no FFT or complex support).
- upsample_nearest: integer-factor nearest up-sampling with expand + reshape
  (F.interpolate lowers to gather/scatter on Neuron, which is slow in backward).
- conv1d_matmul / patch_conv1d: nn.Conv1d as slices + matmul (im2col), or the
  NKI conv1d kernel of nkilib (utils.neuron_conv_nki; WAVEFIT_CONV_NKI=0 turns
  the NKI kernels off).
"""

import math
import os
import functools
import typing as tp

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------

def on_neuron(x: torch.Tensor) -> bool:
    """True when `x` lives on a Neuron device."""
    return x.device.type == 'neuron'


def _force(name: str) -> tp.Optional[bool]:
    """Read a tri-state switch (for the CPU tests): '1' forces on, '0' forces off, unset = auto."""
    v = os.environ.get(name)
    if v is None or v == '':
        return None
    return v not in ('0', 'false', 'False')


def use_real_stft(x: torch.Tensor) -> bool:
    """WAVEFIT_REAL_STFT=1/0 forces the real-valued STFT on/off."""
    f = _force('WAVEFIT_REAL_STFT')
    return on_neuron(x) if f is None else f


def use_upsample_reshape(x: torch.Tensor) -> bool:
    """WAVEFIT_UPSAMPLE_RESHAPE=1/0 forces the expand+reshape up-sampling on/off."""
    f = _force('WAVEFIT_UPSAMPLE_RESHAPE')
    return on_neuron(x) if f is None else f


# ---------------------------------------------------------------------------
# Real-valued STFT
# ---------------------------------------------------------------------------

def _stft_plan(n_fft: int, win_size: int, hop_size: int):
    """Static layout of one STFT resolution.

    torch.stft centres a `win_size` window inside an `n_fft` frame, so only
    `win_size` samples of each frame are non-zero after windowing. A frame is
    assembled from `n_blk` consecutive hop-sized blocks (K = n_blk * hop_size
    samples, K >= win_size); the DFT matrix has zero rows outside the window.
    """
    assert win_size <= n_fft
    left = (n_fft - win_size) // 2          # offset of the window inside a frame
    n_blk = math.ceil(win_size / hop_size)
    return left, n_blk


@functools.lru_cache(maxsize=None)
def _dft_matrix_f64(n_fft: int, win_size: int, hop_size: int, window_key: bytes):
    window = torch.frombuffer(bytearray(window_key), dtype=torch.float64)
    left, n_blk = _stft_plan(n_fft, win_size, hop_size)
    K = n_blk * hop_size
    n_bins = n_fft // 2 + 1
    n = torch.arange(win_size, dtype=torch.float64) + left
    k = torch.arange(n_bins, dtype=torch.float64)
    ang = 2 * math.pi * torch.outer(n, k) / n_fft                     # (win, n_bins)
    W = torch.zeros(K, 2 * n_bins, dtype=torch.float64)
    W[:win_size, :n_bins] = window[:, None] * torch.cos(ang)
    W[:win_size, n_bins:] = -window[:, None] * torch.sin(ang)
    return W


def dft_matrix(n_fft: int, win_size: int, hop_size: int, window: torch.Tensor) -> torch.Tensor:
    """(K, 2 * n_bins) matrix [cos | -sin] including the window, on CPU, float32.

    Built in float64 from the window values, so it is deterministic and can be
    stored as a module buffer (no lru_cache lookup inside a traced forward).
    """
    w = window.detach().to('cpu', torch.float64).contiguous()
    assert w.numel() == win_size, f"window length {w.numel()} != win_size {win_size}"
    return _dft_matrix_f64(n_fft, win_size, hop_size, w.numpy().tobytes()).float()


def _reverse_last(x: torch.Tensor) -> torch.Tensor:
    """x.flip(-1), as a product with the exchange (anti-identity) matrix: the
    reverse op on a sliced tensor can fail to compile on Neuron (NCC_IBIR549).
    Multiplying by 0/1 and adding zeros is exact."""
    n = x.shape[-1]
    i = torch.arange(n, device=x.device)
    J = (i[:, None] + i[None, :] == n - 1).to(x.dtype)
    return torch.matmul(x, J)


def _reflect_pad(x: torch.Tensor, p: int, p_right: tp.Optional[int] = None) -> torch.Tensor:
    """F.pad(x, (p, p_right), mode='reflect') for the last dim (p_right defaults to p),
    with slices and reversals."""
    q = p if p_right is None else p_right
    L = x.shape[-1]
    assert p < L and q < L, "reflect padding must be shorter than the signal"
    rev = _reverse_last if on_neuron(x) else (lambda t: t.flip(-1))
    parts = [x]
    if p:
        parts.insert(0, rev(x[..., 1:p + 1]))
    if q:
        parts.append(rev(x[..., L - q - 1:L - 1]))
    return torch.cat(parts, dim=-1)


def _reflection_pad1d_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not on_neuron(x):
        return F.pad(x, self.padding, mode='reflect')
    return _reflect_pad(x, self.padding[0], self.padding[1])


def patch_reflection_pad1d(module: torch.nn.Module) -> int:
    """Route every nn.ReflectionPad1d in `module` through _reflect_pad on Neuron (the
    discriminator's input padding failed to compile, NCC_ISIS901). Returns the count."""
    import types
    n = 0
    for m in module.modules():
        if isinstance(m, torch.nn.ReflectionPad1d):
            m.forward = types.MethodType(_reflection_pad1d_forward, m)
            n += 1
    return n


def real_stft(x: torch.Tensor, n_fft: int, win_size: int, hop_size: int,
              dft: torch.Tensor) -> tp.Tuple[torch.Tensor, torch.Tensor]:
    """Real and imaginary parts of torch.stft(x, n_fft, hop_size, win_size, window,
    center=True, pad_mode='reflect', onesided=True), each (bs, n_fft//2+1, n_frames).

    Args:
        x: (bs, L) signal.
        dft: matrix from `dft_matrix` (moved to x's device / dtype by the caller).
    """
    assert x.dim() == 2
    bs, L = x.shape
    left, n_blk = _stft_plan(n_fft, win_size, hop_size)
    n_bins = n_fft // 2 + 1
    n_frames = 1 + L // hop_size
    xp = _reflect_pad(x, n_fft // 2)
    # samples needed from offset `left`: (n_frames + n_blk - 1) hop-sized blocks
    need = (n_frames + n_blk - 1) * hop_size
    seg = xp[:, left:left + need]
    if seg.shape[-1] < need:  # only the zero rows of the DFT matrix read these
        seg = F.pad(seg, (0, need - seg.shape[-1]))
    blocks = seg.reshape(bs, n_frames + n_blk - 1, hop_size)
    if use_conv_nki(x):
        from utils import neuron_conv_nki
        return polyphase_dft(blocks, dft, lambda xb, wT: neuron_conv_nki.conv1d_nki_wT(xb, wT, None, 0, 1))
    frames = torch.cat([blocks[:, j:j + n_frames] for j in range(n_blk)], dim=-1)  # (bs, T, K)
    spec = torch.matmul(frames, dft.to(frames.dtype))                              # (bs, T, 2F)
    re = spec[..., :n_bins].transpose(1, 2)
    im = spec[..., n_bins:].transpose(1, 2)
    return re, im


def polyphase_dft(blocks: torch.Tensor, dft: torch.Tensor, conv=None) -> tp.Tuple[torch.Tensor, torch.Tensor]:
    """The frame-by-frame DFT of `real_stft` without building the frames.

    Frame t is hop-sized blocks t .. t+n_blk-1, so `frames @ dft` is a stride-1 convolution
    over the block index with hop_size input channels (the samples of a block), n_blk taps
    and 2 * n_bins output channels, whose filters are the rows of the DFT matrix. The output
    comes out as (bs, 2 * n_bins, n_frames), already in the layout of torch.stft.

    Args:
        blocks: (bs, n_frames + n_blk - 1, hop_size).
        dft: (n_blk * hop_size, 2 * n_bins) matrix from `dft_matrix`.
        conv: conv(x [bs, Cin, L], wT [K, Cin, Cout]) -> [bs, Cout, L - K + 1]; F.conv1d if None.
    """
    hop = blocks.shape[-1]
    n_blk = dft.shape[0] // hop
    n_bins = dft.shape[1] // 2
    wT = dft.to(blocks.dtype).reshape(n_blk, hop, 2 * n_bins)
    xb = blocks.transpose(1, 2)
    spec = F.conv1d(xb, wT.permute(2, 1, 0)) if conv is None else conv(xb, wT)
    return spec[:, :n_bins], spec[:, n_bins:]


def real_stft_power(x: torch.Tensor, n_fft: int, win_size: int, hop_size: int,
                    dft: torch.Tensor) -> torch.Tensor:
    """|STFT|^2, (bs, n_fft//2+1, n_frames)."""
    re, im = real_stft(x, n_fft, win_size, hop_size, dft)
    return re * re + im * im


# ---------------------------------------------------------------------------
# Other replacements
# ---------------------------------------------------------------------------

def upsample_nearest(x: torch.Tensor, factor: int) -> torch.Tensor:
    """F.interpolate(x, size=x.shape[-1] * factor) (mode='nearest') for an integer
    factor: every sample repeated `factor` times. Backward is a reshape and a sum."""
    if not use_upsample_reshape(x):
        return F.interpolate(x, size=x.shape[-1] * factor)
    return x.unsqueeze(-1).expand(*x.shape, factor).reshape(*x.shape[:-1], x.shape[-1] * factor)


def real_stft_power_fp32(x: torch.Tensor, n_fft: int, win_size: int, hop_size: int,
                         dft: torch.Tensor) -> torch.Tensor:
    """real_stft_power computed in float32 even inside an autocast region, the
    same precision torch.stft uses."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        return real_stft_power(x.float(), n_fft, win_size, hop_size, dft.float())


# ---------------------------------------------------------------------------
# Training setup
# ---------------------------------------------------------------------------

def setup_neuron_training(wavefit: torch.nn.Module, discriminator: tp.Optional[torch.nn.Module] = None,
                          loss_modules: tp.Sequence[torch.nn.Module] = ()) -> None:
    """Prepare the models for training on a NeuronCore (modules already on the device).

    - nn.Conv1d -> conv1d_forward (the NKI kernel, or conv1d_matmul).
    - torch.compile units: each generator block (first conv, DBlock, FiLM, UBlock, last conv),
      the gain adjustment, each loss module (forward and target terms), and the discriminator
      with the loss terms that use it (features of the real audio, generator loss terms, the
      batched discriminator loss; the units of scripts/neuron_bench.py). Smaller units (one
      graph per conv) and the whole generator as one graph both measured slower on trn2, and
      with the discriminator forward compiled on its own the training step failed to compile
      (NCC_IIIT901). The T iterations share the graphs (the step index is a tensor).
    """
    def comp(fn):
        return torch.compile(fn, backend='neuron', dynamic=False)

    # the blocks of one class share a code object: one compiled graph per instance and mode
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)

    patch_conv1d(wavefit)
    gen = wavefit.generator
    for m in [gen.first_conv, gen.last_conv, *gen.downsample, *gen.film, *gen.upsample]:
        if any(True for _ in m.parameters()):   # EmptyFiLM has nothing to compile
            m.compile(backend='neuron', dynamic=False)
    wavefit.adjust_gain = comp(wavefit.adjust_gain)
    for lm in loss_modules:
        lm.compile(backend='neuron', dynamic=False)
        for name in ('target_specs', 'target_mel'):
            if hasattr(lm, name):
                setattr(lm, name, comp(getattr(lm, name)))
    if discriminator is not None:
        patch_conv1d(discriminator)
        patch_reflection_pad1d(discriminator)
        for name in ('features', 'compute_G_loss', 'compute_D_loss_batched'):
            setattr(discriminator, name, comp(getattr(discriminator, name)))


# ---------------------------------------------------------------------------
# Input preparation on the host
# ---------------------------------------------------------------------------

class ShapedNoiseCollate:
    """DataLoader collate_fn that also prepares the WaveFit inputs on the CPU.

    `WaveFit.mel.get_shaped_noise` (mel spectrogram, cepstral envelope,
    minimum-phase filter, STFT / iSTFT of the noise) needs no gradient and uses
    FFTs and complex tensors, which the Neuron compiler does not support.
    Running the upstream code unchanged in the DataLoader workers keeps it off
    the device. The batch becomes (audios, mel_spec, r_noise, pstft_spec).
    """

    def __init__(self, args_mel: dict):
        self.args_mel = dict(args_mel)
        self._mel = None  # built lazily inside each worker process

    def __call__(self, items):
        from utils.audio_utils import MelSpectrogram
        if self._mel is None:
            self._mel = MelSpectrogram(**self.args_mel)
        audios = torch.stack([it[0] for it in items], dim=0)
        with torch.no_grad():
            mel_spec, r_noise, pstft_spec = self._mel.get_shaped_noise(audios)
        return audios, mel_spec, r_noise, pstft_spec


# ---------------------------------------------------------------------------
# Conv1d as im2col (slices) + matmul
# ---------------------------------------------------------------------------

def use_conv_matmul(x: torch.Tensor) -> bool:
    """WAVEFIT_CONV_MATMUL=1/0 forces the matmul form of Conv1d on/off."""
    f = _force('WAVEFIT_CONV_MATMUL')
    return on_neuron(x) if f is None else f


def _zero_pad(x: torch.Tensor, left: int, right: int) -> torch.Tensor:
    """F.pad(x, (left, right)) on the last dim, as a concatenation with zeros
    (a pad op in a large graph hit NCC_ILNI902 in neuronx-cc 2.29)."""
    parts = []
    if left:
        parts.append(x.new_zeros(*x.shape[:-1], left))
    parts.append(x)
    if right:
        parts.append(x.new_zeros(*x.shape[:-1], right))
    return torch.cat(parts, dim=-1) if len(parts) > 1 else x


def _im2col_1d(x: torch.Tensor, K: int, stride: int, padding: int, dilation: int, groups: int):
    """(N, C, L) -> (N, groups, C/groups * K, L_out), taps ordered as weight.view(C_out, C/groups * K).

    Built from contiguous slices only: a stride s is handled by viewing the padded
    signal as (L/s, s) and slicing both axes, so backward is pad + add."""
    N, C, L = x.shape
    if padding:
        x = _zero_pad(x, padding, padding)
    Lp = L + 2 * padding
    L_out = (Lp - dilation * (K - 1) - 1) // stride + 1
    taps = []
    if stride == 1:
        for k in range(K):
            o = k * dilation
            taps.append(x[..., o:o + L_out])
    else:
        need = -(-max(Lp, (L_out - 1) * stride + dilation * (K - 1) + 1) // stride) * stride
        if need > Lp:
            x = _zero_pad(x, 0, need - Lp)
        # phase-major (N, C, s, L/s): one transpose, then every tap is a contiguous slice
        xr = x.reshape(N, C, need // stride, stride).transpose(2, 3).contiguous()
        for k in range(K):
            q, r = divmod(k * dilation, stride)
            taps.append(xr[:, :, r, q:q + L_out])
    cols = torch.stack(taps, dim=2)                                  # (N, C, K, L_out)
    return cols.reshape(N, groups, (C // groups) * K, L_out), L_out


def conv1d_matmul(x: torch.Tensor, weight: torch.Tensor, bias: tp.Optional[torch.Tensor],
                  stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1) -> torch.Tensor:
    """F.conv1d(x, weight, bias, stride, padding, dilation, groups) (zero padding) as matmuls.

    The Neuron decomposition of conv1d's weight gradient is a convolution whose kernel
    is the whole output gradient (length L_out), which compiles slowly and runs slowly
    for long sequences, and grouped convolutions are split into one convolution per
    group. Here the weight gradient is a plain matmul contracting over (N, L_out)."""
    if torch.is_autocast_enabled(x.device.type):
        dt = torch.get_autocast_dtype(x.device.type)
        x, weight = x.to(dt), weight.to(dt)
        bias = bias.to(dt) if bias is not None else None
    C_out, C_in_g, K = weight.shape
    N = x.shape[0]
    if K == 1 and stride == 1 and padding == 0 and groups == 1:
        y = torch.matmul(weight.reshape(C_out, C_in_g), x)
    else:
        cols, L_out = _im2col_1d(x, K, stride, padding, dilation, groups)
        w = weight.reshape(groups, C_out // groups, C_in_g * K)
        if groups == 1:
            y = torch.matmul(w[0], cols[:, 0])                         # (N, C_out, L_out)
        else:
            y = torch.einsum('gok,ngkl->ngol', w, cols).reshape(N, C_out, L_out)
    if bias is not None:
        y = y + bias[None, :, None]
    return y


def block_diagonal_weight(weight: torch.Tensor, groups: int) -> torch.Tensor:
    """The (C_out, C_in, K) weight of a dense conv equal to a grouped conv with `weight`
    (C_out, C_in // groups, K): zero outside the diagonal blocks. Products with 0 and 1 are
    exact, and the gradient flows back to the grouped weight."""
    C_out, C_in_g, K = weight.shape
    w = weight.reshape(groups, C_out // groups, C_in_g, K)
    eye = torch.eye(groups, dtype=weight.dtype, device=weight.device)
    return torch.einsum('gh,goik->gohik', eye, w).reshape(C_out, groups * C_in_g, K)


class _PhaseSplit(torch.autograd.Function):
    """[N, C, n, s] -> [N, s*C, n] (phase r of channel c at r*C + c) as strided slices; the
    gradient interleaves the phase gradients back with one stack instead of the sum of
    zero-padded slices that autograd builds for the slices."""

    @staticmethod
    def forward(ctx, xb):
        ctx.s = xb.shape[-1]
        return torch.cat([xb[..., r] for r in range(ctx.s)], dim=1)

    @staticmethod
    def backward(ctx, g):
        return torch.stack(g.chunk(ctx.s, dim=1), dim=-1)


def conv1d_polyphase(x: torch.Tensor, weight: torch.Tensor, bias: tp.Optional[torch.Tensor],
                     stride: int, padding: int, conv=None, phase_major: bool = False) -> torch.Tensor:
    """F.conv1d(x, weight, bias, stride, padding) (groups 1, dilation 1) as a stride-1 conv.

    With s = stride, input sample l*s + k is phase r = k % s of block l + k // s. Splitting
    the (zero-padded) input into its s phases as channels and the K taps into ceil(K / s)
    taps per phase gives a stride-1 conv with C_in*s input channels:
        W'[o, c*s + r, j] = W[o, c, j*s + r]  (zero when j*s + r >= K),
    or with phase_major, channel r*C_in + c: the phases as strided slices concatenated along
    the channels instead of one transpose (_PhaseSplit). No input copies per tap are made.
    On trn2, for the first generator DBlock, the transpose form feeding the NKI kernel failed
    to compile (NCC_IIIT901), and so did the slices with autograd's gradient of the slices
    (NCC_IGCA030); _PhaseSplit compiles. For the stride-4
    discriminator layers the slices were 10 to 25 times slower than the transpose, so
    neuron_compat uses phase_major for ungrouped convolutions only.

    conv: conv(x [N, Cin, L], weight [Cout, Cin, K], bias) -> stride-1 valid conv; F.conv1d if None.
    """
    s = stride
    C_out, C_in, K = weight.shape
    N, _, L = x.shape
    L_out = (L + 2 * padding - K) // s + 1
    Kp = -(-K // s)
    n_blk = L_out + Kp - 1
    need = n_blk * s                                   # padded samples read, from offset 0
    right = need - (L + padding)
    xp = _zero_pad(x, padding, max(right, 0))
    if right < 0:
        xp = xp[..., :need]
    xb = xp.reshape(N, C_in, n_blk, s)
    wb = _zero_pad(weight, 0, Kp * s - K).reshape(C_out, C_in, Kp, s)
    if phase_major:
        xs = _PhaseSplit.apply(xb)                                                 # [N, s*C_in, n_blk]
        wp = torch.cat([wb[..., r] for r in range(s)], dim=1)                     # [C_out, s*C_in, Kp]
    else:
        xs = xb.transpose(2, 3).reshape(N, C_in * s, n_blk)
        wp = wb.transpose(2, 3).reshape(C_out, C_in * s, Kp)
    if conv is None:
        return F.conv1d(xs, wp, bias)
    return conv(xs, wp, bias)


def nki_enabled() -> bool:
    """The NKI convolution kernels are used on Neuron unless WAVEFIT_CONV_NKI=0."""
    return _force('WAVEFIT_CONV_NKI') is not False


def use_conv_nki(x: torch.Tensor) -> bool:
    """Convolutions (and the STFT) on `x` use the NKI kernels."""
    return on_neuron(x) and nki_enabled()


def _conv1d_polyphase_nki(self, x: torch.Tensor) -> torch.Tensor:
    """Strided (grouped) conv as stride-1 NKI convolutions over the input phases.

    The groups of a grouped convolution are merged into super-groups
    (neuron_conv_nki.polyphase_merge), each run as one block-diagonal dense convolution:
    the extra FLOPs are the merge factor instead of the number of groups."""
    from utils import neuron_conv_nki
    s, g = self.stride[0], self.groups
    C_out, C_in_g, K = self.weight.shape
    co_g = C_out // g
    m = neuron_conv_nki.polyphase_merge(self)    # groups per super-group
    if g == 1 or m == g:
        w = self.weight if g == 1 else block_diagonal_weight(self.weight, g)
        return conv1d_polyphase(x, w, self.bias, s, self.padding[0],
                                conv=lambda xs, wp, b: neuron_conv_nki.conv1d_nki(xs, wp, b, 0, 1, wgrad_nki=False),
                                phase_major=g == 1)
    n_sg = g // m
    cin_sg, cout_sg = C_in_g * m, co_g * m
    outs = []
    for i in range(n_sg):
        w = block_diagonal_weight(self.weight[i * cout_sg:(i + 1) * cout_sg], m)
        b = self.bias[i * cout_sg:(i + 1) * cout_sg] if self.bias is not None else None
        outs.append(conv1d_polyphase(x[:, i * cin_sg:(i + 1) * cin_sg], w, b, s, self.padding[0],
                                     conv=lambda xs, wp, bb: neuron_conv_nki.conv1d_nki(xs, wp, bb, 0, 1, wgrad_nki=False)))
    return torch.cat(outs, dim=1)


def conv1d_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Drop-in forward for nn.Conv1d (zero padding) that uses conv1d_matmul on Neuron."""
    if not use_conv_matmul(x) or self.padding_mode != 'zeros' or isinstance(self.padding, str):
        return self._conv_forward(x, self.weight, self.bias)
    if use_conv_nki(x):
        from utils import neuron_conv_nki
        if neuron_conv_nki.supported(self):
            return neuron_conv_nki.conv1d_nki(x, self.weight, self.bias, self.padding[0], self.dilation[0])
        if neuron_conv_nki.supported_polyphase(self):
            return _conv1d_polyphase_nki(self, x)
    return conv1d_matmul(x, self.weight, self.bias, self.stride[0], self.padding[0],
                         self.dilation[0], self.groups)


def patch_conv1d(module: torch.nn.Module) -> int:
    """Route every nn.Conv1d in `module` through conv1d_forward (parameters and
    state_dict are unchanged; the original path is kept off Neuron). Returns the count."""
    import types
    n = 0
    for m in module.modules():
        if isinstance(m, torch.nn.Conv1d) and not getattr(m, '_wavefit_conv_matmul', False):
            m.forward = types.MethodType(conv1d_forward, m)
            m._wavefit_conv_matmul = True
            n += 1
    if n and nki_enabled() and any(p.device.type == 'neuron' for p in module.parameters()):
        # register the NKI ops now: registering them while torch.compile traces the first
        # block splits that block's graph, so it would compile differently from the others
        from utils import neuron_conv_nki
        neuron_conv_nki.op()
    return n


def fix_hydra_argparse():
    """hydra-core 1.3 gives argparse a non-string help object (shell completion), which
    Python 3.14 rejects ("badly formed help string"); skip argparse's check for such help."""
    import argparse
    import sys
    if sys.version_info < (3, 14) or getattr(argparse._ActionsContainer, '_wavefit_patched', False):
        return
    check = argparse._ActionsContainer._check_help

    def _check_help(self, action):
        if action.help is None or isinstance(action.help, str):
            check(self, action)
    argparse._ActionsContainer._check_help = _check_help
    argparse._ActionsContainer._wavefit_patched = True


def allreduce_gradients(params) -> None:
    """Average the gradients of `params` over the data-parallel processes (no-op for one process).

    src/trainer.py runs the models through `accel.unwrap_model`, so the DistributedDataParallel
    wrapper of Accelerate never sees the forward pass and does not reduce the gradients (each
    process would train its own copy). On Neuron the gradients are averaged here instead: one
    all-reduce over all gradients flattened into one buffer. The buffer is padded to a multiple
    of 128 elements and divided as a 2-D view (a 1-D elementwise op of another length is slow on
    Neuron), and copied back with one _foreach_copy_ (for the 8 cores of a trn2.3xlarge, 27 ms
    with a 1-D division and one copy per tensor, for the 134 generator gradients)."""
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return
    by_dtype = {}
    for p in params:
        if p.grad is not None:
            by_dtype.setdefault(p.grad.dtype, []).append(p.grad)
    for grads in by_dtype.values():
        sizes = [g.numel() for g in grads]
        n = sum(sizes)
        pad = -n % 128
        flat = torch.cat([g.reshape(-1) for g in grads] + ([grads[0].new_zeros(pad)] if pad else []))
        dist.all_reduce(flat)
        flat = flat.view(128, -1).div_(dist.get_world_size()).view(-1)
        torch._foreach_copy_(grads, [t.view_as(g) for t, g in zip(torch.split(flat[:n], sizes), grads)])
