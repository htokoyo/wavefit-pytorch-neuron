"""
Check the NKI convolutions of WaveFit on a NeuronCore against the CPU.

Runs the generator and the discriminator once on the CPU to record the input shape of every
nn.Conv1d, then, for each distinct convolution that takes an NKI path on Neuron (stride-1 NKI
conv, or the polyphase form of strided and grouped convs), compiles it alone on the NeuronCore
(forward and backward, bf16 autocast as in training) and compares the output, the input
gradient and the weight gradient with float32 F.conv1d on the CPU.

Run it after changing the Neuron SDK, NEURON_LOGICAL_NC_CONFIG or the model configuration:
the nkilib conv1d kernel has returned wrong values for some shapes (see README, "Known
limitations").

    NEURON_RT_VISIBLE_CORES=0 python scripts/neuron_conv_check.py --bs 5

Prints one `CONV_CHECK {...}` JSON line per convolution and `CONV_CHECK_OK` (exit 0) when all
relative errors are below --tol, else `CONV_CHECK_FAIL` (exit 1).
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))

import torch  # noqa: E402


def conv_shapes(cfg, bs: int, L: int):
    """{key: (module, input shape)} for every distinct nn.Conv1d of G and D (CPU forward pass)."""
    import hydra
    from utils.neuron_compat import ShapedNoiseCollate
    torch.manual_seed(0)
    G = hydra.utils.instantiate(cfg.generator.model)
    D = hydra.utils.instantiate(cfg.discriminator.model)
    seen = {}

    def hook(m, args):
        x = args[0]
        key = (m.in_channels, m.out_channels, m.kernel_size[0], m.stride[0], m.padding[0],
               m.dilation[0], m.groups, tuple(x.shape))
        seen.setdefault(key, m)
    hs = [m.register_forward_pre_hook(hook) for mod in (G, D) for m in mod.modules()
          if isinstance(m, torch.nn.Conv1d)]
    col = ShapedNoiseCollate(dict(cfg.generator.model.args_mel))
    audios, mel, r_noise, pstft = col([(0.1 * torch.randn(1, L), {}) for _ in range(bs)])
    with torch.no_grad():
        G(r_noise, torch.log(mel.clamp(min=1e-8)), pstft, return_only_last=True)
        D(audios, return_feature=True)
    for h in hs:
        h.remove()
    return seen


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='wavefit-3', help='config name under configs/model/')
    p.add_argument('--bs', type=int, default=5, help='batch size per NeuronCore')
    p.add_argument('--length', type=int, default=36000, help='samples per segment')
    p.add_argument('--tol', type=float, default=2e-2, help='largest relative error (max |a - b| / max |b|)')
    args = p.parse_args()

    import torch_neuronx  # noqa: F401
    from omegaconf import OmegaConf
    from utils import neuron_conv_nki
    from utils.neuron_compat import patch_conv1d
    cfg = OmegaConf.load(os.path.join(ROOT, 'configs', 'model', f'{args.model}.yaml'))
    dev = torch.device('neuron')
    convs = {k: m for k, m in conv_shapes(cfg, args.bs, args.length).items()
             if neuron_conv_nki.supported(m) or neuron_conv_nki.supported_polyphase(m)}
    print(f'{len(convs)} distinct convolutions on NKI paths '
          f'(NEURON_LOGICAL_NC_CONFIG={os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2")})', flush=True)
    ok = True
    for (ci, co, K, s, pad, d, g, x_shape), src in convs.items():
        torch.manual_seed(1)
        m = torch.nn.Conv1d(ci, co, K, stride=s, padding=pad, dilation=d, groups=g)
        with torch.no_grad():   # bf16-exact inputs: the remaining error is the device computation
            m.weight.copy_(m.weight.bfloat16().float())
            m.bias.copy_(m.bias.bfloat16().float())
        x = torch.randn(*x_shape).bfloat16().float()
        xr = x.clone().requires_grad_()
        yr = m(xr)
        gy = torch.randn_like(yr).bfloat16().float()
        yr.backward(gy)
        ref = (yr.detach(), xr.grad, m.weight.grad.clone())
        md = torch.nn.Conv1d(ci, co, K, stride=s, padding=pad, dilation=d, groups=g).to(dev)
        md.load_state_dict({k: v.to(dev) for k, v in m.state_dict().items()})
        patch_conv1d(md)

        def f(x_, md=md):
            with torch.autocast('neuron', dtype=torch.bfloat16):
                return md(x_)
        res = {'conv': [ci, co, K, s, pad, d, g], 'input': list(x_shape),
               'path': 'nki' if neuron_conv_nki.supported(src) else 'polyphase'}
        try:
            t0 = time.perf_counter()
            xd = x.to(dev).requires_grad_()
            y = torch.compile(f, backend='neuron', dynamic=False)(xd)
            y.backward(gy.to(dev).to(y.dtype))
            got = (y.float().cpu(), xd.grad.float().cpu(), md.weight.grad.float().cpu())
            res['compile_s'] = round(time.perf_counter() - t0, 1)
            res['rel_err_y_gx_gw'] = [float(f'{float((a - r).abs().max() / r.abs().max()):.3g}') for a, r in zip(got, ref)]
            res['ok'] = all(e < args.tol for e in res['rel_err_y_gx_gw'])
        except Exception as e:  # report and continue with the next convolution
            msg = str(e)
            i = msg.find('NCC_')
            res['error'] = (msg[max(i - 80, 0):i + 160] if i >= 0 else msg[:300]).replace('\n', ' ')
            res['ok'] = False
        ok &= res['ok']
        print('CONV_CHECK ' + json.dumps(res), flush=True)
    print('CONV_CHECK_OK' if ok else 'CONV_CHECK_FAIL', flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
