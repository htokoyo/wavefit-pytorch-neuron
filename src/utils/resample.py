"""
Band-limited resampling without torchaudio (the AWS Neuron environment has no torchaudio wheel
for its torch version).

The same algorithm and defaults as `torchaudio.transforms.Resample` (windowed-sinc interpolation
with a Hann window, lowpass_filter_width=6, rolloff=0.99), adapted from torchaudio's
`torchaudio/functional/functional.py` (BSD 2-Clause License, Copyright (c) 2017 Facebook Inc.
(Soumith Chintala)). tests/test_neuron_compat.py compares it with values from torchaudio.
"""

import math

import torch
import torch.nn.functional as F


def sinc_resample_kernel(orig_freq: int, new_freq: int, lowpass_filter_width: int = 6,
                         rolloff: float = 0.99, dtype: torch.dtype = torch.float32):
    """(kernel [new, 1, 2 * width + orig], width) for orig_freq -> new_freq, both divided by their gcd."""
    gcd = math.gcd(int(orig_freq), int(new_freq))
    orig, new = int(orig_freq) // gcd, int(new_freq) // gcd
    base_freq = min(orig, new) * rolloff
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    idx = torch.arange(-width, width + orig, dtype=torch.float64)[None, None] / orig
    # the output phases in float32, the taps in float64, as torchaudio computes them
    t = (torch.arange(0, -new, -1)[:, None, None] / new).float() + idx
    t = (t * base_freq).clamp(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    kernel = torch.where(t == 0, torch.ones_like(t), t.sin() / t) * window * (base_freq / orig)
    return kernel.to(dtype), width


def resample(waveform: torch.Tensor, orig_freq: int, new_freq: int) -> torch.Tensor:
    """torchaudio.transforms.Resample(orig_freq, new_freq)(waveform) for a float waveform (..., L)."""
    if int(orig_freq) == int(new_freq):
        return waveform
    gcd = math.gcd(int(orig_freq), int(new_freq))
    orig, new = int(orig_freq) // gcd, int(new_freq) // gcd
    kernel, width = sinc_resample_kernel(orig_freq, new_freq, dtype=waveform.dtype)
    shape = waveform.shape
    x = waveform.reshape(-1, shape[-1])
    n, length = x.shape
    x = F.pad(x, (width, width + orig))
    y = F.conv1d(x[:, None], kernel.to(x.device), stride=orig)    # (n, new, L / orig)
    y = y.transpose(1, 2).reshape(n, -1)
    y = y[..., :math.ceil(new * length / orig)]
    return y.reshape(*shape[:-1], y.shape[-1])
