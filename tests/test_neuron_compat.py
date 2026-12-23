"""CPU checks that the Neuron replacements compute the same function as the
upstream code (float64 for exactness, float32 for the training precision)."""
import os

import pytest
import torch
import torch.nn.functional as F

from utils import neuron_compat as nc

RESOLUTIONS = [(512, 360, 80), (1024, 900, 150), (2048, 1800, 300), (2048, 1200, 300)]


@pytest.fixture
def force(monkeypatch):
    def _set(**kv):
        for k, v in kv.items():
            monkeypatch.setenv(k, v)
    return _set


@pytest.mark.parametrize('n_fft,win,hop', RESOLUTIONS)
@pytest.mark.parametrize('L', [36000, 36300])
def test_real_stft_matches_torch_stft(n_fft, win, hop, L):
    torch.manual_seed(0)
    x = torch.randn(3, L, dtype=torch.float64)
    w = torch.hann_window(win, dtype=torch.float64)
    ref = torch.stft(x, n_fft, hop_length=hop, win_length=win, window=w, center=True,
                     normalized=False, onesided=True, return_complex=True)
    dft = nc.dft_matrix(n_fft, win, hop, w).double()
    re, im = nc.real_stft(x, n_fft, win, hop, dft)
    assert re.shape == ref.real.shape
    # the float32 DFT matrix limits agreement to ~1e-7 relative
    scale = ref.abs().max()
    assert (re - ref.real).abs().max() / scale < 1e-6
    assert (im - ref.imag).abs().max() / scale < 1e-6


@pytest.mark.parametrize('n_fft,win,hop', RESOLUTIONS)
def test_real_stft_power_grad_matches(n_fft, win, hop):
    torch.manual_seed(1)
    x0 = torch.randn(2, 36000, dtype=torch.float64)
    w = torch.hann_window(win, dtype=torch.float64)
    g = torch.randn(2, n_fft // 2 + 1, 1 + 36000 // hop, dtype=torch.float64)

    x = x0.clone().requires_grad_()
    ref = torch.view_as_real(torch.stft(x, n_fft, hop_length=hop, win_length=win, window=w, center=True,
                                        onesided=True, return_complex=True)).pow(2).sum(-1)
    (ref * g).sum().backward()
    gr = x.grad

    x = x0.clone().requires_grad_()
    dft = nc.dft_matrix(n_fft, win, hop, w).double()
    out = nc.real_stft_power(x, n_fft, win, hop, dft)
    (out * g).sum().backward()
    assert (out - ref).abs().max() / ref.abs().max() < 1e-6
    assert (x.grad - gr).abs().max() / gr.abs().max() < 1e-6


@pytest.mark.parametrize('factor', [2, 3, 5])
def test_upsample_nearest_is_exact(factor, force):
    force(WAVEFIT_UPSAMPLE_RESHAPE='1')
    torch.manual_seed(2)
    x0 = torch.randn(2, 7, 1203, dtype=torch.float64)
    g = torch.randn(2, 7, 1203 * factor, dtype=torch.float64)
    a = x0.clone().requires_grad_()
    ra = F.interpolate(a, size=a.shape[-1] * factor)
    (ra * g).sum().backward()
    b = x0.clone().requires_grad_()
    rb = nc.upsample_nearest(b, factor)
    (rb * g).sum().backward()
    assert torch.equal(ra, rb)
    assert torch.allclose(a.grad, b.grad, rtol=0, atol=1e-12)


def _make_inputs(bs=2, L=36000, seed=3):
    from utils.audio_utils import MelSpectrogram
    torch.manual_seed(seed)
    args = dict(sr=24000, n_fft=2048, win_size=1200, hop_size=300, n_mels=128, fmin=20., fmax=12000.)
    audio = 0.3 * torch.randn(bs, 1, L)
    mel = MelSpectrogram(**args)
    mel_spec, r_noise, pstft = mel.get_shaped_noise(audio)
    return args, audio, mel_spec, r_noise, pstft


def test_losses_and_gain_match_with_real_stft(force):
    from model import WaveFit
    from loss import MRSTFTLoss, MELMAELoss
    args, audio, mel_spec, r_noise, pstft = _make_inputs()
    # float32: the upstream path builds float32 windows inside MRSTFTLoss.forward
    torch.manual_seed(4)
    G = WaveFit(num_iteration=3, args_mel=args)
    mr, mm = MRSTFTLoss(), MELMAELoss()
    logmel = torch.log(mel_spec.clamp(min=1e-8))

    def run():
        G.zero_grad()
        preds = G(r_noise, logmel, pstft)
        loss = 0.
        for p in preds:
            ls = mr(p, audio)
            ls.update(mm(p, audio))
            loss = loss + 2.5 * ls['G/mrstft_sc_loss'] + 2.5 * ls['G/mrstft_mag_loss'] + ls['G/mel_mae_loss']
        loss.backward()
        return preds[-1].detach(), loss.detach(), [p.grad.clone() for p in G.parameters()]

    force(WAVEFIT_REAL_STFT='0', WAVEFIT_UPSAMPLE_RESHAPE='0')
    y_ref, l_ref, g_ref = run()
    force(WAVEFIT_REAL_STFT='1', WAVEFIT_UPSAMPLE_RESHAPE='1')
    y_new, l_new, g_new = run()
    # float32 rounding of a different summation order; WaveFit amplifies input perturbations
    assert (y_new - y_ref).abs().max() / y_ref.abs().max() < 1e-4
    assert abs((l_new - l_ref).item()) / abs(l_ref.item()) < 1e-5
    worst = max(((a - b).norm() / (b.norm() + 1e-30)).item() for a, b in zip(g_new, g_ref))
    assert worst < 5e-3, worst


def test_generator_tensor_step_matches_int_step():
    from model import Generator
    torch.manual_seed(5)
    for me in (False, True):
        G = Generator(3, memory_efficient=me).double()
        y = torch.randn(1, 1, 3000, dtype=torch.float64)
        m = torch.randn(1, 128, 10, dtype=torch.float64)
        for t in range(3):
            a = G(y, m, t)
            b = G(y, m, torch.tensor([t]))
            assert torch.equal(a, b)


def test_shaped_noise_collate_shapes():
    args, *_ = _make_inputs(bs=1)
    col = nc.ShapedNoiseCollate(args)
    items = [(0.1 * torch.randn(1, 36000), {}) for _ in range(3)]
    audios, mel_spec, r_noise, pstft = col(items)
    assert audios.shape == (3, 1, 36000) and r_noise.shape == (3, 1, 36000)
    assert mel_spec.shape == (3, 128, 120) and pstft.shape == (3, 1025, 120)


def test_reverse_last_is_exact():
    torch.manual_seed(6)
    for n in (256, 512, 1024):
        x = torch.randn(5, n)
        assert torch.equal(nc._reverse_last(x), x.flip(-1))


CONV_CASES = [  # (C_in, C_out, K, stride, padding, dilation, groups, L)
    (1, 32, 5, 1, 2, 1, 1, 3000), (32, 32, 3, 1, 1, 1, 1, 3000), (32, 128, 3, 2, 1, 1, 1, 3000),
    (128, 256, 3, 3, 1, 1, 1, 3000), (256, 512, 5, 5, 2, 1, 1, 3000), (128, 128, 3, 1, 4, 4, 1, 3000),
    (512, 512, 3, 1, 8, 8, 1, 600), (128, 768, 3, 1, 1, 1, 1, 120), (128, 1, 3, 1, 1, 1, 1, 3000),
    (32, 32, 1, 1, 0, 1, 1, 3000), (32, 64, 1, 2, 0, 1, 1, 3000),
    (1, 16, 15, 1, 0, 1, 1, 3014), (16, 64, 41, 4, 20, 1, 4, 3000), (64, 256, 41, 4, 20, 1, 16, 750),
    (256, 1024, 41, 4, 20, 1, 64, 188), (1024, 1024, 41, 4, 20, 1, 256, 47), (1024, 1024, 5, 1, 2, 1, 1, 12),
]


@pytest.mark.parametrize('cin,cout,K,s,p,d,g,L', CONV_CASES)
def test_conv1d_matmul_matches(cin, cout, K, s, p, d, g, L):
    torch.manual_seed(7)
    x0 = torch.randn(2, cin, L, dtype=torch.float64)
    w0 = torch.randn(cout, cin // g, K, dtype=torch.float64)
    b0 = torch.randn(cout, dtype=torch.float64)
    ref = F.conv1d(x0, w0, b0, s, p, d, g)
    gy = torch.randn_like(ref)
    xs = [t.clone().requires_grad_() for t in (x0, w0, b0)]
    (F.conv1d(*xs, s, p, d, g) * gy).sum().backward()
    xm = [t.clone().requires_grad_() for t in (x0, w0, b0)]
    out = nc.conv1d_matmul(*xm, s, p, d, g)
    assert out.shape == ref.shape
    (out * gy).sum().backward()
    assert (out - ref).abs().max() / ref.abs().max() < 1e-12
    for a, b in zip(xm, xs):
        assert (a.grad - b.grad).abs().max() / b.grad.abs().max() < 1e-12


def test_patch_conv1d_keeps_state_dict(force):
    from model import Generator
    G = Generator(3, memory_efficient=False)
    keys = list(G.state_dict().keys())
    n = nc.patch_conv1d(G)
    assert n > 0 and list(G.state_dict().keys()) == keys
    force(WAVEFIT_CONV_MATMUL='1')
    y = torch.randn(1, 1, 3000)
    m = torch.randn(1, 128, 10)
    a = G(y, m, 1)
    force(WAVEFIT_CONV_MATMUL='0')
    b = G(y, m, 1)
    assert (a - b).abs().max() / b.abs().max() < 1e-5


@pytest.mark.parametrize('n_fft,win,hop', RESOLUTIONS)
def test_polyphase_dft_matches_torch_stft(n_fft, win, hop):
    """The convolution form used with the NKI conv kernel (here with F.conv1d)."""
    torch.manual_seed(5)
    L = 36000
    x = torch.randn(2, L, dtype=torch.float64)
    w = torch.hann_window(win, dtype=torch.float64)
    ref = torch.stft(x, n_fft, hop_length=hop, win_length=win, window=w, center=True,
                     onesided=True, return_complex=True)
    dft = nc.dft_matrix(n_fft, win, hop, w).double()
    left, n_blk = nc._stft_plan(n_fft, win, hop)
    n_frames = 1 + L // hop
    xp = nc._reflect_pad(x, n_fft // 2)
    need = (n_frames + n_blk - 1) * hop
    seg = F.pad(xp[:, left:left + need], (0, max(0, need - (xp.shape[-1] - left))))
    blocks = seg.reshape(2, n_frames + n_blk - 1, hop)
    re, im = nc.polyphase_dft(blocks, dft)
    scale = ref.abs().max()
    assert re.shape == ref.real.shape
    assert (re - ref.real).abs().max() / scale < 1e-6
    assert (im - ref.imag).abs().max() / scale < 1e-6


def test_target_specs_give_the_same_losses():
    from loss import MRSTFTLoss, MELMAELoss
    torch.manual_seed(6)
    target = 0.3 * torch.randn(2, 1, 36000)
    pred = (target + 0.05 * torch.randn_like(target)).requires_grad_()
    mr, mm = MRSTFTLoss(), MELMAELoss()
    a = mr(pred, target)
    a.update(mm(pred, target))
    b = mr(pred, target, target_specs=mr.target_specs(target))
    b.update(mm(pred, target, target_mel=mm.target_mel(target)))
    for k in a:
        assert torch.equal(a[k], b[k]), k


@pytest.mark.parametrize('cin,cout,K,s,p,g', [(16, 64, 41, 4, 20, 4), (1024, 1024, 41, 4, 20, 256), (64, 256, 41, 4, 20, 16)])
def test_grouped_conv_as_block_diagonal_dense(cin, cout, K, s, p, g):
    """A grouped conv equals the dense conv with block_diagonal_weight, values and gradients."""
    torch.manual_seed(7)
    x0 = torch.randn(2, cin, 600, dtype=torch.float64)
    w0 = torch.randn(cout, cin // g, K, dtype=torch.float64)
    b0 = torch.randn(cout, dtype=torch.float64)
    gy = torch.randn(2, cout, (600 + 2 * p - K) // s + 1, dtype=torch.float64)
    outs = []
    for f in (lambda x, w, b: F.conv1d(x, w, b, s, p, 1, g),
              lambda x, w, b: F.conv1d(x, nc.block_diagonal_weight(w, g), b, s, p)):
        x, w, b = (t.clone().requires_grad_() for t in (x0, w0, b0))
        y = f(x, w, b)
        y.backward(gy)
        outs.append((y.detach(), x.grad, w.grad, b.grad))
    for a, r in zip(outs[1], outs[0]):
        assert (a - r).abs().max() / r.abs().max() < 1e-12


def test_audio_io_soundfile_fallback_matches(tmp_path, monkeypatch):
    """data.audio_io without torchaudio (the Neuron environment) reads the same samples."""
    import numpy as np
    import soundfile as sf
    from data import audio_io
    a = (0.5 * np.random.RandomState(0).randn(2, 5000)).astype('float32')
    p = str(tmp_path / 'x.wav')
    sf.write(p, a.T, 24000, subtype='FLOAT')
    info = audio_io.get_audio_metadata(p, cache=False)
    assert info == {'sample_rate': 24000, 'num_frames': 5000, 'num_channels': 2}
    got = audio_io.load_audio_with_pad(p, info, 24000, 6000, 1000)
    ref = torch.from_numpy(a[:, 1000:])
    assert got.shape == (2, 6000)
    assert torch.equal(got[:, :4000], ref) and torch.equal(got[:, 4000:], torch.zeros(2, 2000))


@pytest.mark.parametrize('pad', [(7, 7), (3, 5), (0, 4)])
def test_reflection_pad1d_patch_matches(pad, force):
    torch.manual_seed(8)
    x0 = torch.randn(2, 3, 50, dtype=torch.float64)
    g = torch.randn(2, 3, 50 + sum(pad), dtype=torch.float64)
    outs = []
    for patched in (False, True):
        m = torch.nn.Sequential(torch.nn.ReflectionPad1d(pad))
        if patched:
            assert nc.patch_reflection_pad1d(m) == 1
        x = x0.clone().requires_grad_()
        y = nc._reflect_pad(x, *pad) if patched else m(x)
        y.backward(g)
        outs.append((y.detach(), x.grad))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])


@pytest.mark.parametrize('cin,cout,K,s,p,L', [(16, 64, 41, 4, 20, 3000), (32, 128, 3, 2, 1, 1000), (128, 256, 3, 3, 1, 900),
                                              (256, 512, 5, 5, 2, 600), (1024, 1024, 41, 4, 20, 563), (4, 8, 7, 3, 0, 101)])
@pytest.mark.parametrize('phase_major', [False, True])
def test_conv1d_polyphase_matches(cin, cout, K, s, p, L, phase_major):
    torch.manual_seed(9)
    x0 = torch.randn(2, cin, L, dtype=torch.float64)
    w0 = torch.randn(cout, cin, K, dtype=torch.float64)
    b0 = torch.randn(cout, dtype=torch.float64)
    ref_y = F.conv1d(x0, w0, b0, s, p)
    gy = torch.randn_like(ref_y)
    outs = []
    for f in (lambda x, w, b: F.conv1d(x, w, b, s, p), lambda x, w, b: nc.conv1d_polyphase(x, w, b, s, p, phase_major=phase_major)):
        x, w, b = (t.clone().requires_grad_() for t in (x0, w0, b0))
        y = f(x, w, b)
        y.backward(gy)
        outs.append((y.detach(), x.grad, w.grad, b.grad))
    for a, r in zip(outs[1], outs[0]):
        assert a.shape == r.shape
        assert (a - r).abs().max() / r.abs().max() < 1e-12


@pytest.mark.parametrize('cin,cout,K,s,p,g,L', [(16, 64, 41, 4, 20, 4, 3000), (64, 256, 41, 4, 20, 16, 900),
                                                (256, 1024, 41, 4, 20, 64, 600), (1024, 1024, 41, 4, 20, 256, 563)])
def test_grouped_polyphase_super_groups(cin, cout, K, s, p, g, L, monkeypatch):
    """The grouped strided conv as block-diagonal dense convs over merged groups (the NKI conv
    replaced by F.conv1d) matches the grouped F.conv1d, values and gradients."""
    from utils import neuron_conv_nki
    monkeypatch.setattr(neuron_conv_nki, 'conv1d_nki', lambda x, w, b, pad, dil, wgrad_nki=True: F.conv1d(x, w, b, padding=pad, dilation=dil))
    torch.manual_seed(10)
    m = torch.nn.Conv1d(cin, cout, K, stride=s, padding=p, groups=g).double()
    assert neuron_conv_nki.supported_polyphase(m)
    x0 = torch.randn(2, cin, L, dtype=torch.float64)
    outs = []
    for f in (m.forward, lambda x: nc._conv1d_polyphase_nki(m, x)):
        m.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_()
        y = f(x)
        y.backward(torch.ones_like(y) * torch.linspace(-1, 1, y.shape[-1], dtype=y.dtype))
        outs.append((y.detach(), x.grad, m.weight.grad.clone(), m.bias.grad.clone()))
    for a, r in zip(outs[1], outs[0]):
        assert a.shape == r.shape
        assert (a - r).abs().max() / r.abs().max() < 1e-12


@pytest.mark.parametrize('lnc', ['1', '2'])
def test_polyphase_selection(lnc, force):
    """Which strided convolutions take the polyphase NKI path."""
    from utils import neuron_conv_nki
    force(NEURON_LOGICAL_NC_CONFIG=lnc)
    expect = (True, False, True, True)
    convs = [torch.nn.Conv1d(32, 128, 3, stride=2, padding=1),           # first generator DBlock
             torch.nn.Conv1d(128, 128, 3, stride=2, padding=1),          # wider DBlock
             torch.nn.Conv1d(16, 64, 41, stride=4, padding=20, groups=4),  # discriminator
             torch.nn.Conv1d(1024, 1024, 41, stride=4, padding=20, groups=256)]
    assert tuple(neuron_conv_nki.supported_polyphase(c) for c in convs) == expect


def test_fix_hydra_argparse():
    """Non-string help objects (hydra's shell-completion help) pass; malformed help strings still fail."""
    import argparse
    import sys
    nc.fix_hydra_argparse()
    nc.fix_hydra_argparse()   # idempotent

    class Lazy:
        def __repr__(self):
            return 'lazy help'
    p = argparse.ArgumentParser()
    p.add_argument('--a', action='store_true', help=Lazy())
    p.add_argument('--b', help='ok %(default)s')
    if sys.version_info >= (3, 14):
        with pytest.raises(ValueError):
            p.add_argument('--c', help='bad %(nokey)s')


def test_batched_discriminator_loss_matches():
    """Discriminator.compute_D_loss_batched gives the losses of the separate passes."""
    import hydra
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(os.path.join(os.path.dirname(__file__), '..', 'configs', 'model', 'wavefit-3.yaml'))
    torch.manual_seed(11)
    D = hydra.utils.instantiate(cfg.discriminator.model).double()
    real = 0.1 * torch.randn(2, 1, 8000, dtype=torch.float64)
    fakes = [0.1 * torch.randn(2, 1, 8000, dtype=torch.float64) for _ in range(3)]
    r, fs = D.compute_D_loss_batched(real, fakes)
    assert abs(float(r - D.compute_D_loss(real, mode='real')['D/loss'])) < 1e-12
    for f, x in zip(fs, fakes):
        assert abs(float(f - D.compute_D_loss(x, mode='fake')['D/loss'])) < 1e-12


@pytest.mark.parametrize('lnc,cin,cout,n_calls', [('1', 1024, 1024, 2), ('2', 1024, 1024, 1), ('1', 300, 2050, 2)])
def test_conv_calls_split_output_channels(lnc, cin, cout, n_calls, force, monkeypatch):
    """Convolutions too large for one kernel program are split along C_out (same values)."""
    from utils import neuron_conv_nki
    force(NEURON_LOGICAL_NC_CONFIG=lnc)
    calls = []

    def fake_op(x, wT, b, p, d, wgrad_nki):
        calls.append(wT.shape[2])
        return F.conv1d(x, wT.permute(2, 1, 0), b, padding=p, dilation=d)
    monkeypatch.setattr(neuron_conv_nki, 'op', lambda: fake_op)
    torch.manual_seed(12)
    x = torch.randn(1, cin, 20, dtype=torch.float64)
    wT = torch.randn(3, cin, cout, dtype=torch.float64)
    b = torch.randn(cout, dtype=torch.float64)
    y = neuron_conv_nki._conv_calls(x, wT, b, 1, 2, True)
    assert len(calls) == n_calls and sum(calls) == cout
    ref = F.conv1d(x, wT.permute(2, 1, 0), b, padding=1, dilation=2)
    assert (y - ref).abs().max() / ref.abs().max() < 1e-12


@pytest.mark.parametrize('lnc,expect', [('2', 1280), ('1', 256)])
def test_max_cin_per_lnc(lnc, expect, force):
    """Super-group input-channel cap: the fastest verified value for each LNC."""
    from utils import neuron_conv_nki
    force(NEURON_LOGICAL_NC_CONFIG=lnc)
    assert neuron_conv_nki.max_cin() == expect


@pytest.mark.parametrize('env,expect', [('', True), ('1', True), ('0', False)])
def test_nki_enabled_by_default(env, expect, force):
    """The NKI kernels are on unless WAVEFIT_CONV_NKI=0, and never for CPU tensors."""
    force(WAVEFIT_CONV_NKI=env)
    assert nc.nki_enabled() is expect
    assert nc.use_conv_nki(torch.zeros(1)) is False


def _allreduce_params():
    """Parameters of odd sizes (50 elements in all: the flat buffer is padded) and one without a gradient."""
    m = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Linear(5, 7))
    return list(m.parameters()) + [torch.nn.Parameter(torch.zeros(4))]


def _allreduce_grads(rank):
    g = torch.Generator().manual_seed(rank)
    return [torch.randn(p.shape, generator=g) for p in _allreduce_params()[:-1]]


def _allreduce_worker(rank, world, port, q):
    import torch.distributed as dist
    dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}', rank=rank, world_size=world)
    params = _allreduce_params()
    for p, g in zip(params, _allreduce_grads(rank)):
        p.grad = g
    nc.allreduce_gradients(params)
    q.put((rank, [p.grad.clone() if p.grad is not None else None for p in params]))
    dist.destroy_process_group()


def test_allreduce_gradients_averages_over_processes():
    """allreduce_gradients leaves the mean gradient on every process (2 CPU processes, gloo)
    and leaves parameters without a gradient alone."""
    import socket
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    procs = [ctx.Process(target=_allreduce_worker, args=(r, 2, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    out = dict(q.get(timeout=120) for _ in procs)
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    want = [(a + b) / 2 for a, b in zip(_allreduce_grads(0), _allreduce_grads(1))]
    for r in (0, 1):
        assert out[r][-1] is None
        for g, w in zip(out[r][:-1], want):
            assert torch.equal(g, w)


def test_allreduce_gradients_single_process_is_noop():
    m = torch.nn.Linear(3, 2)
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    nc.allreduce_gradients(m.parameters())
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in m.parameters())


@pytest.mark.parametrize('orig', [16000, 22050, 44100, 48000])
def test_resample_matches_torchaudio(orig):
    """utils.resample.resample equals torchaudio.transforms.Resample(orig, 24000) (values saved from
    torchaudio 2.11 in tests/data/resample_ref.pt), and is the identity for equal rates."""
    from utils.resample import resample
    ref = torch.load(os.path.join(os.path.dirname(__file__), 'data', 'resample_ref.pt'))
    y = resample(ref['x'], orig, 24000)
    assert torch.equal(y, ref[f'{orig}_24000'])
    assert resample(ref['x'], 24000, 24000) is ref['x']
