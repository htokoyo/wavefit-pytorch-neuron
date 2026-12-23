"""
Copyright (C) 2024 Yukara Ikemiya
"""

import os
import sys
sys.dont_write_bytecode = True
import argparse
import math

import hydra
import torch
from accelerate import Accelerator
from omegaconf import OmegaConf

from utils.torch_common import get_rank, get_world_size, print_once
from data.dataset import get_audio_filenames
from data.audio_io import load_audio, save_audio


def make_audio_batch(audio, sample_size: int, overlap: int):
    """
    audio : (ch, L)
    """
    assert 0 <= overlap < sample_size
    L = audio.shape[-1]
    shift = sample_size - overlap

    n_split = math.ceil(max(L - sample_size, 0) / shift) + 1
    # to mono
    audio = audio.mean(0)  # (L)
    batch = []
    for n in range(n_split):
        b = audio[n * shift: n * shift + sample_size]
        if n == n_split - 1:
            b = torch.nn.functional.pad(b, (0, sample_size - len(b)))
        batch.append(b)

    batch = torch.stack(batch, dim=0).unsqueeze(1)  # (n_split, 1, sample_size)
    return batch, L


def cross_fade(preds, overlap: int, L: int):
    """
    preds: (bs, 1, sample_size)
    """
    bs, _, sample_size = preds.shape
    shift = sample_size - overlap
    full_L = sample_size + (bs - 1) * shift
    win = torch.bartlett_window(overlap * 2, device=preds.device)

    buf = torch.zeros(1, full_L, device=preds.device)
    for idx in range(bs):
        pred = preds[idx]  # (1, sample_size)
        ofs = idx * shift
        if idx != 0:
            pred[:, :overlap] *= win[None, :overlap]
        if idx != bs - 1:
            pred[:, -overlap:] *= win[None, overlap:]

        buf[:, ofs:ofs + sample_size] += pred

    buf = buf[..., :L]
    return buf


def generate_neuron(generator, mel_cpu, audio, batch_size: int):
    """AWS Neuron: generate on a NeuronCore.

    The shaped noise and spectrograms are computed on the host with a CPU copy of the mel
    module (FFTs and complex tensors). The batch is padded to `batch_size` by repeating its
    last chunk, so every call runs the same compiled graphs. The generator runs in bf16 with
    autograd recording, as the validation of src/trainer.py does, through the forward graphs
    of the training step (batch 5 and 36000-sample segments reuse the compile cache of
    training): under no_grad, the DBlock graphs fail to compile (NCC_IIIT901, neuronx-cc 2.29),
    and with the default convolution lowering instead they compile but ran slower.
    """
    n = audio.shape[0]
    if n < batch_size:
        audio = torch.cat([audio, audio[-1:].expand(batch_size - n, *audio.shape[1:])], dim=0)
    with torch.no_grad():
        mel_spec, r_noise, pstft_spec = mel_cpu.get_shaped_noise(audio)
    dev = next(generator.parameters()).device
    with torch.enable_grad(), torch.autocast('neuron', dtype=torch.bfloat16):
        pred = generator(r_noise.to(dev), torch.log(mel_spec.clamp(min=1e-8)).to(dev),
                         pstft_spec.to(dev), return_only_last=True)[-1]
    return pred.detach().float().cpu()[:n]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt-dir', type=str, help="Checkpoint directory.")
    parser.add_argument('--input-audio-dir', type=str, help="Root directory which contains input audio files.")
    parser.add_argument('--output-dir', type=str, help="Output directory.")
    parser.add_argument('--sample-size', type=int, default=36000, help="Input sample size.")
    parser.add_argument('--max-batch-size', type=int, default=10, help="Max batch size for inference.")
    parser.add_argument('--overlap-rate', type=float, default=0.02, help="Overlap rate for inference.")
    parser.add_argument('--use-original-name', default=True, type=bool, help="Whether to use an original file name as an output name.")
    args = parser.parse_args()

    ckpt_dir = args.ckpt_dir
    input_audio_dir = args.input_audio_dir
    output_dir = args.output_dir
    sample_size = args.sample_size
    max_batch_size = args.max_batch_size
    overlap_rate = args.overlap_rate
    use_original_name = args.use_original_name

    # Distributed inference
    accel = Accelerator()
    device = accel.device
    rank = get_rank()
    world_size = get_world_size()

    print_once(f"Checkpoint dir  : {ckpt_dir}")
    print_once(f"Input audio dir : {input_audio_dir}")
    print_once(f"Output dir      : {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

    # Load model
    cfg_ckpt = OmegaConf.load(f'{ckpt_dir}/config.yaml')
    generator = hydra.utils.instantiate(cfg_ckpt.model.generator.model)

    model_name = generator.__class__.__name__
    print_once(f"Model class   : {model_name}")

    use_ema_ckpt = os.path.exists(f"{ckpt_dir}/ema_G.pth")
    if use_ema_ckpt:
        print_once("->-> Found EMA checkpoint. Loading model weights from ema_G.pth.")
        raw = torch.load(f"{ckpt_dir}/ema_G.pth", map_location="cpu", weights_only=False)
        state_dict = {k[len("ema_model."):]: v for k, v in raw.items() if k.startswith("ema_model.")}
    else:
        print_once("->-> No EMA checkpoint found. Loading model weights from generator.pth.")
        state_dict = torch.load(f"{ckpt_dir}/generator.pth", map_location="cpu", weights_only=False)

    generator.load_state_dict(state_dict)
    neuron = device.type == 'neuron'
    if neuron:
        import copy
        from utils.neuron_compat import setup_neuron_training
        mel_cpu = copy.deepcopy(generator.mel)
    generator.to(device)
    generator.eval()
    if neuron:
        setup_neuron_training(generator)   # the generator blocks as torch.compile units
    print_once(f"->-> Successfully loaded {model_name} model from checkpoint.")

    hop_size = generator.args_mel['hop_size']
    overlap = math.ceil(sample_size * overlap_rate / hop_size) * hop_size

    # Get audio files
    files, _ = get_audio_filenames(input_audio_dir)
    print_once(f"->-> Found {len(files)} audio files.")
    # Split files
    files = files[rank::world_size]

    for idx, f_path in enumerate(files):
        # load and split audio
        audio, sr = load_audio(f_path)
        audio_batch, L = make_audio_batch(audio, sample_size, overlap)
        n_iter = math.ceil(audio_batch.shape[0] / max_batch_size)

        if not neuron:
            audio_batch = audio_batch.to(device)

        # execute
        preds = []
        for n in range(n_iter):
            batch_ = audio_batch[n * max_batch_size:(n + 1) * max_batch_size]
            if neuron:
                preds.append(generate_neuron(generator, mel_cpu, batch_, max_batch_size))
                continue
            with torch.no_grad():
                mel_spec, r_noise, pstft_spec = generator.mel.get_shaped_noise(batch_)
                pred = generator(r_noise, torch.log(mel_spec.clamp(min=1e-8)), pstft_spec, return_only_last=True)[-1]

            preds.append(pred)

        preds = torch.cat(preds, dim=0)

        # cross-fade
        pred_audio = cross_fade(preds, overlap, L).cpu()

        # save audio
        out_name = os.path.splitext(os.path.basename(f_path))[0] if use_original_name else f"sample_{idx}"
        out_path = f"{output_dir}/{out_name}.wav"
        save_audio(out_path, pred_audio, sr)

    print(f"--- Rank-{rank} : Finished. ---")


if __name__ == '__main__':
    main()
