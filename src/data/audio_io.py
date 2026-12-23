"""
Copyright (C) 2024 Yukara Ikemiya
"""

import math
import json

import torch
from torch.nn import functional as F
try:
    import torchaudio
    from torchaudio import transforms as T
except ImportError:  # no torchaudio wheel for the torch version of the AWS Neuron environment
    torchaudio = None
    import soundfile as sf


def get_audio_metadata(filepath, cache=True):
    try:
        with open(filepath + '.json', 'r') as f:
            info = json.load(f)
        return info
    except Exception:
        try:
            if torchaudio is not None:
                info_ = torchaudio.info(filepath)
                sample_rate = info_.sample_rate
                num_channels = info_.num_channels
                num_frames = info_.num_frames
            else:
                info_ = sf.info(filepath)
                sample_rate, num_channels, num_frames = info_.samplerate, info_.channels, info_.frames

            info = {
                'sample_rate': sample_rate,
                'num_frames': num_frames,
                'num_channels': num_channels
            }
        except Exception:
            # error : cannot open an audio file
            info = {'sample_rate': 0, 'num_frames': 0, 'num_channels': 0}

        if cache:
            with open(filepath + '.json', 'w') as f:
                json.dump(info, f, indent=2)

        return info


def load_audio_with_pad(filepath, info: dict, sr: int, n_samples: int, offset: int):
    sr_in, num_frames = info['sample_rate'], info['num_frames']
    n_samples_in = int(math.ceil(n_samples * (sr_in / sr)))

    # load audio
    ext = filepath.split(".")[-1]
    out_frames = min(n_samples_in, num_frames - offset)

    if torchaudio is not None:
        audio, _ = torchaudio.load(
            filepath, frame_offset=offset, num_frames=out_frames,
            format=ext, backend='soundfile')
    else:  # the same soundfile backend: float32 in [-1, 1], (channels, frames)
        a, _ = sf.read(filepath, start=offset, frames=out_frames, dtype='float32', always_2d=True)
        audio = torch.from_numpy(a.T.copy())

    # resample
    if sr_in != sr:
        if torchaudio is None:   # the same algorithm as T.Resample (utils.resample)
            from utils.resample import resample
            audio = resample(audio, sr_in, sr)[..., :n_samples]
        else:
            resample_tf = T.Resample(sr_in, sr)
            audio = resample_tf(audio)[..., :n_samples]

    # zero pad
    L = audio.shape[-1]
    if L < n_samples:
        audio = F.pad(audio, (0, n_samples - L), value=0.)

    return audio


def load_audio(filepath):
    """(audio [channels, frames] float32, sample_rate), with torchaudio or, without it, soundfile."""
    if torchaudio is not None:
        return torchaudio.load(filepath)
    a, sr = sf.read(filepath, dtype='float32', always_2d=True)
    return torch.from_numpy(a.T.copy()), sr


def save_audio(filepath, audio, sample_rate: int):
    """Write audio [channels, frames] as 32-bit float PCM, with torchaudio or, without it, soundfile."""
    audio = audio.detach().float().cpu()
    if torchaudio is not None:
        torchaudio.save(filepath, audio, sample_rate=sample_rate, encoding='PCM_F')
    else:
        sf.write(filepath, audio.numpy().T, sample_rate, subtype='FLOAT')
