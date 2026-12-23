"""
Training-step benchmark for WaveFit on AWS Trainium (Neuron backend of PyTorch).

Runs the same computation as `Trainer.run_step` (src/trainer.py): three WaveFit
iterations with gain adjustment, MR-STFT / mel / GAN losses, the generator
update, and (with --mode gd) the discriminator update, then reports the step
time and throughput. Inputs (mel spectrogram, shaped noise, pseudo spectrogram)
are prepared on the host as in training with `ShapedNoiseCollate`.

Compiled graphs: one per generator block, one for the gain adjustment with the spectral
losses, one for the discriminator terms of the generator loss, and one each for the loss
targets, the discriminator features of the real audio and the discriminator loss (one
discriminator pass over the real audio and the 3 predictions).

Single NeuronCore:
    python scripts/neuron_bench.py --mode g --bs 5 --amp bf16
Data parallel over the 8 NeuronCores of one Trainium2 chip (NEURON_LOGICAL_NC_CONFIG=1):
    torchrun --nproc_per_node 8 scripts/neuron_bench.py --mode g --bs 5 --amp bf16
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='wavefit-3', help='config name under configs/model/')
    p.add_argument('--mode', choices=['g', 'gd'], default='g',
                   help='g: generator update only (no discriminator); gd: full GAN step as in src/trainer.py')
    p.add_argument('--bs', type=int, default=5, help='batch size per NeuronCore')
    p.add_argument('--amp', choices=['no', 'bf16'], default='bf16')
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--data-dir', default=None, help='directory of wav files (default: random audio)')
    p.add_argument('--breakdown', type=int, default=0, help='also time the phases of one step (adds syncs)')
    p.add_argument('--out', default=None, help='write a JSON summary here (rank 0)')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def setup_device():
    import torch_neuronx  # noqa: F401  registers the 'neuron' device and backends
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    if world > 1:
        dist.init_process_group('neuron')
    return torch.device('neuron'), rank, world


_SYNC_PROBE = []


def sync(dev):
    """Wait for the device: torch_neuronx.synchronize, then a host read of the last
    updated parameter (a host read cannot return before the producing graph ran)."""
    import torch_neuronx
    torch_neuronx.synchronize()
    if _SYNC_PROBE:
        _SYNC_PROBE[-1].detach().reshape(-1)[:1].to('cpu')


def build(args, dev):
    import hydra
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(os.path.join(ROOT, 'configs', 'model', f'{args.model}.yaml'))
    opt_cfg = OmegaConf.load(os.path.join(ROOT, 'configs', 'optimizer', 'default.yaml'))
    torch.manual_seed(args.seed)
    G = hydra.utils.instantiate(cfg.generator.model)
    D = hydra.utils.instantiate(cfg.discriminator.model)
    mrstft = hydra.utils.instantiate(cfg.loss.mrstft)
    melmae = hydra.utils.instantiate(cfg.loss.melmae)
    G, D, mrstft, melmae = G.to(dev), D.to(dev), mrstft.to(dev), melmae.to(dev)
    G.train(), D.train()
    opt_G = hydra.utils.instantiate(opt_cfg.G.optimizer)(params=G.parameters())
    sche_G = hydra.utils.instantiate(opt_cfg.G.scheduler)(optimizer=opt_G)
    opt_D = hydra.utils.instantiate(opt_cfg.D.optimizer)(params=D.parameters())
    sche_D = hydra.utils.instantiate(opt_cfg.D.scheduler)(optimizer=opt_D)
    lambdas = dict(cfg.loss.lambdas)
    return cfg, G, D, mrstft, melmae, (opt_G, sche_G, opt_D, sche_D), lambdas


def make_batch(args, cfg, rank):
    """One host-prepared batch, reused every step (pure compute speed, as a fixed synthetic batch)."""
    from utils.neuron_compat import ShapedNoiseCollate
    L = 36000
    g = torch.Generator().manual_seed(args.seed + rank)
    if args.data_dir:
        import soundfile as sf
        files = sorted(os.path.join(r, f) for r, _, fs in os.walk(args.data_dir) for f in fs if f.endswith('.wav'))
        items = []
        for i in range(args.bs):
            a, _ = sf.read(files[(rank * args.bs + i) % len(files)], dtype='float32', always_2d=True)
            a = torch.from_numpy(a.T[:1, :L].copy())
            a = torch.nn.functional.pad(a, (0, L - a.shape[-1]))
            items.append((a, {}))
    else:
        items = [(0.1 * torch.randn(1, L, generator=g), {}) for _ in range(args.bs)]
    col = ShapedNoiseCollate(dict(cfg.generator.model.args_mel))
    return col(items)


def main():
    args = parse_args()
    dev, rank, world = setup_device()
    cfg, G, D, mrstft, melmae, (opt_G, sche_G, opt_D, sche_D), lambdas = build(args, dev)
    T = G.T
    EPS = 1e-8
    use_d = args.mode == 'gd'
    weight = {k: float(v) for k, v in lambdas.items()}
    if not use_d:
        weight = {k: v for k, v in weight.items() if not k.startswith('G/disc_')}
    amp = torch.autocast(device_type='neuron', dtype=torch.bfloat16, enabled=(args.amp == 'bf16'))

    audios, mel_spec, r_noise, pstft = [t.to(dev) for t in make_batch(args, cfg, rank)]
    logmel = torch.log(mel_spec.clamp(min=EPS))
    steps_t = [torch.tensor([t], dtype=torch.long).to(dev) for t in range(T)]

    # ---- graphs ----------------------------------------------------------------
    def target_feats(audio):
        """Target spectrograms of the losses (no gradient), shared by the T iterations."""
        with torch.no_grad():
            return mrstft.target_specs(audio), melmae.target_mel(audio)

    def g_post(y_t, est, pstft, audio, tgt):
        """y_{t-1} = gain(y_t - est) and the generator losses of one iteration without the
        discriminator terms (weighted, divided by T)."""
        y = G.adjust_gain(y_t - est.float(), pstft)
        ls = mrstft(y, audio, target_specs=tgt[0])
        ls.update(melmae(y, audio, target_mel=tgt[1]))
        loss = sum(weight[k] * ls[k] for k in weight if k in ls) / T
        return y.detach(), loss, {k: v.detach() for k, v in ls.items()}, y

    def g_disc_loss(y, feat_real):
        """The discriminator terms of the generator loss of one iteration (weighted, divided by T)."""
        with amp:
            ls = g_loss_from_features(D(y, return_feature=True), feat_real)
        return sum(weight[k] * ls[k] for k in weight if k in ls) / T, {k: v.detach() for k, v in ls.items()}

    def g_loss_from_features(out_f, out_r):
        """Discriminator.compute_G_loss with the real-audio features computed once per step."""
        import torch.nn.functional as F
        num_D = len(out_f)
        gan, feat = 0., 0.
        for i_d in range(num_D):
            n_layer = len(out_f[i_d])
            gan = gan + (1 - out_f[i_d][-1]).relu().mean()
            fl = 0.
            for i_l in range(n_layer - 1):
                fl = fl + F.l1_loss(out_f[i_d][i_l], out_r[i_d][i_l])
            feat = feat + fl / (n_layer - 1)
        return {'G/disc_gan_loss': gan / num_D, 'G/disc_feat_loss': feat / num_D}

    def real_features(audio):
        with torch.no_grad(), amp:
            return [[f.detach() for f in fs] for fs in D(audio, return_feature=True)]

    def d_loss(audio, preds):
        """Discriminator.compute_D_loss(real) + mean over iterations of compute_D_loss(fake), with
        one discriminator pass over the real audio and the predictions concatenated."""
        with amp:
            bs = audio.shape[0]
            outs = D(torch.cat([audio] + preds, dim=0), return_feature=False)
            real = sum((1 - o[-1][:bs]).relu().mean() for o in outs) / len(outs)
            fake = 0.
            for i in range(len(preds)):
                sl = slice(bs * (i + 1), bs * (i + 2))
                fake = fake + sum((1 + o[-1][sl]).relu().mean() for o in outs) / len(outs) / len(preds)
        return real + fake

    from utils.neuron_compat import patch_conv1d, patch_reflection_pad1d
    patch_conv1d(G), patch_conv1d(D), patch_reflection_pad1d(D)
    import torch._dynamo as dynamo
    dynamo.config.recompile_limit = 64
    target_feats_c = torch.compile(target_feats, backend='neuron', dynamic=False)
    real_features_c = torch.compile(real_features, backend='neuron', dynamic=False)
    d_loss_c = torch.compile(d_loss, backend='neuron', dynamic=False)
    gen = G.generator
    for m in [gen.first_conv, gen.last_conv, *gen.downsample, *gen.film, *gen.upsample]:
        if any(True for _ in m.parameters()):   # EmptyFiLM has nothing to compile
            m.compile(backend='neuron', dynamic=False)
    g_post_c = torch.compile(g_post, backend='neuron', dynamic=False)
    g_disc_loss_c = torch.compile(g_disc_loss, backend='neuron', dynamic=False)

    def g_iter(y_t, logmel, pstft, audio, t, feat_real, tgt):
        """One WaveFit iteration and its generator losses."""
        with amp:
            est = G.generator(y_t, logmel, t)
        y_d, loss, ls, y = g_post_c(y_t, est, pstft, audio, tgt)
        if use_d:
            loss_d, ls_d = g_disc_loss_c(y, feat_real)
            loss = loss + loss_d
            ls.update(ls_d)
        return y_d, loss, ls

    g_params = [p for p in G.parameters()]
    d_params = [p for p in D.parameters()]
    _SYNC_PROBE.append(d_params[-1] if use_d else g_params[-1])

    from utils.neuron_compat import allreduce_gradients as allreduce   # as src/trainer.py

    def update_G():
        torch.nn.utils.clip_grad_norm_(g_params, 1.0)
        opt_G.step()

    def update_D():
        torch.nn.utils.clip_grad_norm_(d_params, 1.0)
        opt_D.step()

    marks = {}

    def mark(name):
        if args.breakdown:
            sync(dev)
            marks[name] = time.perf_counter()

    def step():
        mark('start')
        opt_G.zero_grad()   # set_to_none=True, as src/trainer.py
        feat_real = real_features_c(audios) if use_d else None
        tgt = target_feats_c(audios)
        y = r_noise
        loss_g = 0.
        preds = []
        for t in range(T):
            y, loss_t, _ = g_iter(y, logmel, pstft, audios, steps_t[t], feat_real, tgt)
            loss_g = loss_g + loss_t
            preds.append(y)
        mark('g_fwd')
        loss_g.backward()
        mark('g_bwd')
        allreduce(g_params)
        update_G()
        sche_G.step()
        mark('g_opt')
        if use_d:
            opt_D.zero_grad()
            ld = d_loss_c(audios, preds)
            mark('d_fwd')
            ld.backward()
            mark('d_bwd')
            allreduce(d_params)
            update_D()
            sche_D.step()
            mark('d_opt')
        return loss_g

    # ---- run -------------------------------------------------------------------
    t0 = time.perf_counter()
    first = step()
    first_loss = float(first.item())
    t_first = time.perf_counter() - t0
    for _ in range(args.warmup - 1):
        step()
    sync(dev)
    if rank == 0:
        print(f'WARM first_step_s={t_first:.1f} loss_first={first_loss:.4f}', flush=True)
    times = []
    bd = []
    t_start = time.perf_counter()
    for _ in range(args.steps):
        ts = time.perf_counter()
        last = step()
        sync(dev)
        times.append(time.perf_counter() - ts)
        if args.breakdown:
            ks = list(marks)
            bd.append({ks[i]: marks[ks[i]] - marks[ks[i - 1]] for i in range(1, len(ks))})
    last_loss = float(last.item())
    total = time.perf_counter() - t_start

    times.sort()
    med = times[len(times) // 2]
    res = {
        'model': args.model, 'mode': args.mode, 'bs_per_core': args.bs, 'world': world, 'amp': args.amp,
        'steps': args.steps, 'warmup': args.warmup,
        'first_step_s': round(t_first, 2), 'step_ms_median': round(med * 1e3, 2),
        'step_ms_p10': round(times[len(times) // 10] * 1e3, 2), 'step_ms_p90': round(times[(len(times) * 9) // 10] * 1e3, 2),
        'step_ms_mean_total': round(total / args.steps * 1e3, 2),
        'samples_per_s': round(args.bs * world * args.steps / total, 2),
        'loss_first': first_loss, 'loss_last': last_loss,
        'env': {k: os.environ.get(k) for k in ['NEURON_LOGICAL_NC_CONFIG', 'NEURON_CC_FLAGS', 'WAVEFIT_CONV_NKI']},
    }
    if bd:
        keys = bd[0].keys()
        res['breakdown_ms_median'] = {k: round(sorted(b[k] for b in bd)[len(bd) // 2] * 1e3, 2) for k in keys}
    if rank == 0:
        print('BENCH_RESULT ' + json.dumps(res), flush=True)
        if args.out:
            with open(args.out, 'w') as f:
                json.dump(res, f, indent=2)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
