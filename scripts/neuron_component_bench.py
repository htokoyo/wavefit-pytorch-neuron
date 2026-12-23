"""
Compile and time WaveFit components one at a time on a NeuronCore (forward +
backward through torch.compile), to find which part of a training step fails
to compile or is slow.

    python scripts/neuron_component_bench.py --parts generator,gain,mrstft,melmae --bs 5 --amp bf16

Prints one `COMPONENT {...}` JSON line per part: first-call time (~compile),
forward and backward time, or the error.
"""

import argparse
import json
import os
import sys
import time
import traceback

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))

import torch  # noqa: E402


def block_parts(G, bs, amp, logmel, t):
    """Generator blocks one at a time: down_<i> (first conv / DBlock), film_<i>, up_<i> (UBlock), with
    the activation shapes of a 36000-sample input."""
    gen = G.generator
    lens = [36000, 18000, 9000, 3000, 600]             # after downsample[i]
    chans = [32, 128, 128, 256, 512]
    in_ch = [1, 32, 128, 128, 256]
    in_len = [36000, 36000, 18000, 9000, 3000]
    parts = {}
    for i in range(5):
        def down(x, i=i):
            with amp:
                return gen.downsample[i](x).float().sum()
        down.x_shape = (bs, in_ch[i], in_len[i])
        down.input_grad = i > 0   # the first block reads the (detached) noisy signal
        parts[f'down_{i}'] = down

        def film(x, i=i):
            with amp:
                sh, sc = gen.film[i](x, t)
                out = sh.float().sum()
                if sc is not None:
                    out = out + sc.float().sum()
            return out
        film.x_shape = (bs, chans[i], lens[i])
        parts[f'film_{i}'] = film
    # UBlock i: input channels / length, FiLM shift/scale from film[4-i]
    up_in = [(768, 120), (512, 600), (512, 3000), (256, 9000), (128, 18000)]
    for i in range(5):
        cin, lin = up_in[i]
        f = gen.upsample[i].factor
        hid = gen.upsample[i].block1.out_channels

        def up(x, i=i, hid=hid, L=lin * f):
            sh = torch.zeros(bs, hid, L, device=x.device)
            sc = torch.ones(bs, hid, L, device=x.device)
            with amp:
                return gen.upsample[i](x, sh, sc).float().sum()
        up.x_shape = (bs, cin, lin)
        parts[f'up_{i}'] = up

    def encode(x):
        with amp:
            out = gen.encode(x, t)
        return sum(sh.float().sum() + (sc.float().sum() if sc is not None else 0.) for sh, sc in out)
    encode.x_shape = (bs, 1, 36000)
    encode.input_grad = False
    parts['encode'] = encode

    def first(x):
        with amp:
            return gen.first_conv(x).float().sum()
    first.x_shape = (bs, 128, 120)
    first.input_grad = False   # the log mel spectrogram
    parts['first_conv'] = first

    def last(x):
        with amp:
            return gen.last_conv(x).float().sum()
    last.x_shape = (bs, 128, 36000)
    parts['last_conv'] = last
    return parts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--parts', default='generator,gain,mrstft,melmae')
    p.add_argument('--bs', type=int, default=5)
    p.add_argument('--amp', choices=['no', 'bf16'], default='bf16')
    p.add_argument('--model', default='wavefit-3')
    p.add_argument('--reps', type=int, default=10)
    args = p.parse_args()

    import torch_neuronx
    import hydra
    from omegaconf import OmegaConf
    from utils.neuron_compat import ShapedNoiseCollate

    dev = torch.device('neuron')
    cfg = OmegaConf.load(os.path.join(ROOT, 'configs', 'model', f'{args.model}.yaml'))
    torch.manual_seed(0)
    G = hydra.utils.instantiate(cfg.generator.model).to(dev)
    D = hydra.utils.instantiate(cfg.discriminator.model).to(dev)
    mrstft = hydra.utils.instantiate(cfg.loss.mrstft).to(dev)
    from utils.neuron_compat import patch_conv1d, patch_reflection_pad1d
    patch_conv1d(G), patch_conv1d(D), patch_reflection_pad1d(D)
    melmae = hydra.utils.instantiate(cfg.loss.melmae).to(dev)
    amp = torch.autocast(device_type='neuron', dtype=torch.bfloat16, enabled=(args.amp == 'bf16'))
    col = ShapedNoiseCollate(dict(cfg.generator.model.args_mel))
    audios, mel_spec, r_noise, pstft = [t.to(dev) for t in col([(0.1 * torch.randn(1, 36000), {}) for _ in range(args.bs)])]
    logmel = torch.log(mel_spec.clamp(min=1e-8))
    t1 = torch.tensor([1], dtype=torch.long).to(dev)

    def sync(x):
        torch_neuronx.synchronize()
        x.detach().reshape(-1)[:1].to('cpu')

    # each part: fn(x) -> scalar loss; fn.input_grad (default True): x needs a gradient, as in training
    def part_generator(y):
        with amp:
            return G.generator(y, logmel, t1).float().sum()
    part_generator.input_grad = False   # y_t is detached between the WaveFit iterations

    def part_gain(y):
        return G.adjust_gain(y, pstft).pow(2).mean()

    def part_mrstft(y):
        ls = mrstft(y, audios)
        return ls['G/mrstft_sc_loss'] + ls['G/mrstft_mag_loss']

    def part_melmae(y):
        return melmae(y, audios)['G/mel_mae_loss']

    def part_dgen(y):
        with amp:
            out = D(y, return_feature=True)
        return sum(sum(f.float().mean() for f in o) for o in out)

    parts = {'generator': part_generator, 'gain': part_gain, 'mrstft': part_mrstft,
             'melmae': part_melmae, 'disc': part_dgen}
    parts.update(block_parts(G, args.bs, amp, logmel, t1))

    params = [prm for m in (G, D) for prm in m.parameters()]

    def backward_output(x):
        """A tensor written by the backward pass: the input gradient, else a weight gradient."""
        if x.grad is not None:
            return x.grad
        return next(prm.grad for prm in params if prm.grad is not None)

    for name in args.parts.split(','):
        fn = parts[name]
        x_shape = getattr(fn, 'x_shape', (args.bs, 1, 36000))
        x0 = (0.1 * torch.randn(*x_shape)).to(dev)
        cfn = torch.compile(fn, backend='neuron', dynamic=False)
        input_grad = getattr(fn, 'input_grad', True)   # as in the training step
        res = {'part': name, 'bs': args.bs, 'amp': args.amp, 'input_grad': input_grad}
        try:
            t0 = time.perf_counter()
            x = x0.clone().requires_grad_(input_grad)
            out = cfn(x)
            out.backward()
            sync(backward_output(x))
            res['first_call_s'] = round(time.perf_counter() - t0, 1)
            fw, bw = [], []
            for _ in range(args.reps):
                x = x0.clone().requires_grad_(input_grad)
                for prm in params:
                    prm.grad = None
                ta = time.perf_counter()
                out = cfn(x)
                sync(out)
                tb = time.perf_counter()
                out.backward()
                sync(backward_output(x))
                tc = time.perf_counter()
                fw.append(tb - ta)
                bw.append(tc - tb)
            fw.sort(), bw.sort()
            res['fwd_ms'] = round(fw[len(fw) // 2] * 1e3, 2)
            res['bwd_ms'] = round(bw[len(bw) // 2] * 1e3, 2)
        except Exception as e:  # report and continue with the next part
            msg = str(e)
            i = msg.find('NCC_')
            res['error'] = (msg[i - 40:i + 200] if i >= 0 else msg[:300]).replace('\n', ' ')
            traceback.print_exc(limit=2)
        print('COMPONENT ' + json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
