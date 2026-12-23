# 💬 WaveFit | A lightweight and fast speech vocoder

> **AWS Neuron (Trainium) fork.** The `aws-neuron` branch of this fork adds training on
> AWS Trainium; see [AWS Neuron (Trainium)](#aws-neuron-trainium). The rest of this README
> is the upstream documentation. Upstream is
> [yukara-ikemiya/wavefit-pytorch](https://github.com/yukara-ikemiya/wavefit-pytorch);
> this fork is not maintained by the upstream author.

This is an unofficial implementation of **`WaveFit`**[1]
which is **a state-of-the-art lightweight/fast speech vocoder** from Google Research.

![WaveFit](./assets/fig/wavefit.png)

This repository supports:
- 🔥 Full implementation and training code for the `WaveFit` [1] model
- 🔥 Memory-efficient architecture used in [**Miipher-2**](https://arxiv.org/abs/2505.04457) [3]
- 🔥 `GAN-WaveNeXt2` (WaveFitNeXt) [6], a WaveNeXt-based generator that trades model size for a large speed-up of inference over `WaveFit`
- 🔥 Distributed training with multiple GPUs / multiple Nodes

# 📢 UPDATES

- Jul 7, 2026: 👋 Now supports `GAN-WaveNeXt2` (WaveFitNeXt) [6], a fast `WaveNeXt`-based [4] alternative generator
- May 18, 2025: 👋 Now supports memory-efficient WaveFit architecture used in [**Miipher-2**](https://arxiv.org/abs/2505.04457) [3]
 
# AWS Neuron (Trainium)

## Change History

Newest first.

| Date | Change |
|---|---|
| 2026-12-23 | Initial release, on the Neuron SDK 2.34.1 (torch 2.14 with torch-neuronx 2.14.3.1, neuronx-cc 2.29.40821, NKI 0.8.1), based on upstream commit `38f8708`. Trains WaveFit-3 on one Trainium2 chip (`trn2.3xlarge`, data parallel over its 8 NeuronCores with `NEURON_LOGICAL_NC_CONFIG=1`): 92.3 samples/s with the generator losses only and 34.9 samples/s with the full GAN step (generator and discriminator updates), both at batch 5 per core. With the default 4 logical NeuronCores (`NEURON_LOGICAL_NC_CONFIG=2`): 67.2 and 11.5 samples/s. `src/inference.py` also runs on a NeuronCore. |

## Install on Neuron

Tested on a `trn2.3xlarge` with Neuron SDK 2.34.1 (Neuron runtime 2.36.47, driver 2.32.27), Python
3.14. The Neuron driver and runtime come from the
[Neuron DLAMI](https://awsdocs-neuron.readthedocs-hosted.com/) or the Neuron setup guide.
There is no torchaudio wheel for torch 2.14; without it, audio is read and written with
soundfile (the backend torchaudio uses here) and resampled to the model's sample rate with
`src/utils/resample.py` (the output of `torchaudio.functional.resample`).

```sh
python3.14 -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -c constraints-neuron.txt -r requirements-neuron.txt
```

The CPU test suite checks every Neuron replacement against the upstream code:

```sh
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q tests
```

## Training on Neuron

`src/train.py` selects the Neuron device through Accelerate when the Neuron runtime is
present. Set in every shell:

```sh
. .venv/bin/activate
export TORCH_NEURONX_NEFF_CACHE_DIR=$HOME/.cache/wavefit-neff   # compiled graphs, reused across runs
export NEURON_LOGICAL_NC_CONFIG=1            # one NeuronCore per physical core (8 on a trn2.3xlarge); faster here than the default 2
export NEURON_RT_VISIBLE_CORES=0             # NeuronCores to use
```

With `NEURON_LOGICAL_NC_CONFIG=2` (the default: 4 logical NeuronCores of 2 physical cores
each on a `trn2.3xlarge`) everything below also runs, with 4 cores instead of 8. The two
settings compile to different graphs, so they need separate compile caches or a recompile.

One NeuronCore, batch 5, bf16 (the first step compiles for about 10 to 15 minutes; later
runs reuse the cache):

```sh
WANDB_MODE=disabled python src/train.py trainer.output_dir=outputs/neuron \
    'data.train.dir_list=[/path/to/LibriTTS_R/train-clean-100]' \
    'data.test.dir_list=[/path/to/LibriTTS_R/dev-clean]' \
    trainer.batch_size=5 trainer.amp=bf16
```

`trainer.batch_size` is the global batch (Accelerate `split_batches=True`). For the 8
NeuronCores of a `trn2.3xlarge` (`NEURON_LOGICAL_NC_CONFIG=1`), batch 5 per core:

```sh
NEURON_RT_VISIBLE_CORES=0-7 WANDB_MODE=disabled torchrun --standalone --nproc_per_node 8 \
    src/train.py trainer.output_dir=outputs/neuron \
    'data.train.dir_list=[/path/to/LibriTTS_R/train-clean-100]' \
    'data.test.dir_list=[/path/to/LibriTTS_R/dev-clean]' \
    trainer.batch_size=40 trainer.amp=bf16
```

With `NEURON_LOGICAL_NC_CONFIG=2`, use `NEURON_RT_VISIBLE_CORES=0-3`, `--nproc_per_node 4`
and `trainer.batch_size=20`.

On Neuron, `src/train.py` drops the last incomplete batch of each epoch (fixed shapes), runs
the validation through the forward graphs of the training step (with autograd recording,
no backward pass), and generates the logged samples with a CPU copy of the generator.
`trainer.max_steps` stops the training after that many steps.

## Inference on Neuron

`src/inference.py` runs the generator on a NeuronCore when the Neuron runtime is present. The
shaped noise is computed on the host, each batch is padded to `--max-batch-size` (fixed
shapes), and the generator blocks run in bf16 through the forward graphs of the training step
(with autograd recording, see "Known limitations"). With `--max-batch-size 5` and the default
`--sample-size 36000` it reuses the compile cache of training at batch 5:

```sh
NEURON_RT_VISIBLE_CORES=0 python src/inference.py --ckpt-dir outputs/neuron/ckpt/latest \
    --input-audio-dir /path/to/wavs --output-dir outputs/neuron/generated --max-batch-size 5
```

One batch of 5 segments (1.5 s of audio each, 3 WaveFit iterations) takes 0.14 s on one
NeuronCore (`NEURON_LOGICAL_NC_CONFIG=1`), the host-side noise included. Against the float32
generator on the CPU with the same noise, the signal-to-error ratio of the output is 30 dB
(bf16, the checkpoint of the 8-core `src/train.py` run below).
Checkpoints written on Neuron hold Neuron tensors; `src/inference.py` loads them to the CPU
first, so they also run on other backends.

## Benchmarks

`scripts/neuron_bench.py` runs the same computation as the training step of `src/trainer.py`
(`Trainer.run_step`) on a fixed batch and reports the step time; with `torchrun` it runs data parallel over the
NeuronCores of the chip:

```sh
# generator losses only (no discriminator), one NeuronCore
NEURON_RT_VISIBLE_CORES=0 python scripts/neuron_bench.py --mode g --bs 5 --amp bf16
# full GAN step, data parallel over the 8 NeuronCores of a trn2.3xlarge (NEURON_LOGICAL_NC_CONFIG=1)
NEURON_RT_VISIBLE_CORES=0-7 torchrun --standalone --nproc_per_node 8 scripts/neuron_bench.py \
    --mode gd --bs 5 --amp bf16 --steps 50 --warmup 10
```

`scripts/neuron_component_bench.py` compiles and times single blocks (forward and
backward), for finding the slow part of a step.

`scripts/neuron_conv_check.py` compares every convolution of the generator and the
discriminator that takes an NKI kernel (output, input gradient and weight gradient) with
float32 on the CPU, and prints `CONV_CHECK_OK` when all agree:

```sh
NEURON_RT_VISIBLE_CORES=0 python scripts/neuron_conv_check.py --bs 5
```

## What changes on Neuron

Each change applies only on the Neuron backend; other backends keep the upstream code
path. `tests/test_neuron_compat.py` checks the replacements against the upstream
implementation on the CPU (float64 where the replacement is exact).

| Area | On Neuron | Why |
|---|---|---|
| STFT (MR-STFT loss, mel loss, gain adjustment) | Real-valued windowed DFT, run as a stride-1 convolution over hop-sized blocks (polyphase form) on the NKI conv kernel (as frames times a DFT matrix with `WAVEFIT_CONV_NKI=0`) | neuronx-cc has no FFT or complex dtype; building the frames creates many small DMA transfers |
| Shaped noise, mel spectrogram and pseudo spectrogram of the inputs | Computed in the DataLoader workers on the host (`ShapedNoiseCollate`), upstream code unchanged | They need no gradient and use FFTs and complex tensors |
| Reflect padding | Reversal as a product with an exchange matrix | `flip` on a sliced tensor fails to compile (NCC_IBIR549) |
| Nearest up-sampling in `UBlock` | `expand` + `reshape` | `F.interpolate` lowers to gather / scatter, which is slow in the backward pass |
| `nn.Conv1d` | `conv1d_matmul` (shifted slices + matmul). Stride-1 convolutions with at least 64 channels (or a single input or output channel) use the NKI `conv1d` kernel of nkilib for the forward and input gradient, and an NKI kernel in this repository for the weight gradient of up to 6 taps (`src/utils/nki_conv1d_wgrad.py`). `WAVEFIT_CONV_NKI=0` turns the NKI kernels off (every convolution through `conv1d_matmul`) | The default lowering of the conv weight gradient is a convolution with the whole output gradient as its kernel; the matmul form copies shifted inputs through device memory |
| Strided convolutions: the grouped ones of the discriminator, and those with fewer than 64 input channels (first generator DBlock) | The input is split into its `stride` phases, which makes the convolution a stride-1 convolution with `C_in * stride` channels and `ceil(K / stride)` taps (polyphase form) on the NKI kernel. Groups are merged into block-diagonal dense convolutions of up to 1024 output channels and 1280 input channels (256 with `NEURON_LOGICAL_NC_CONFIG=1`; the fastest verified values) | The grouped form (one matmul per group) reached 44 GB of host memory while compiling and was stopped; the dense im2col form failed to compile (NCC_ISIS901). For the first DBlock, the forward pass drops from about 20 ms to 3 ms |
| Discriminator update | One discriminator pass over the real audio and the 3 predictions concatenated (`Discriminator.compute_D_loss_batched`) | Same values (the discriminator has no batch statistics), with one compiled graph run once instead of four times |
| Zero padding in convolutions | Concatenation with zeros | `F.pad` in a large graph is slow and failed to compile (NCC_ILNI902) |
| Reflection padding of the discriminator (`nn.ReflectionPad1d`) | The reflect padding above | Same as reflect padding |
| Generator step index | A 1-element tensor | One compiled graph serves every WaveFit iteration |
| Target terms of the losses | Target spectrograms and discriminator features of the real audio once per step instead of once per iteration | Same values |
| Compile units | One `torch.compile` graph per generator block (first conv, DBlock, FiLM, UBlock, last conv), for the gain adjustment, each loss and the discriminator | One graph for the whole generator, and one graph per convolution, both ran slower |
| Gradients with more than one process | `allreduce_gradients` (`src/utils/neuron_compat.py`) averages the generator and discriminator gradients over the processes, one flat all-reduce per model, before the gradient clipping | The trainer calls the models through `accelerator.unwrap_model`, so the gradient hooks of the DDP wrapper never run and each process trained its own replica. The upstream trainer has the same issue on GPUs; it is fixed here on Neuron only |
| Audio I/O and resampling without torchaudio | soundfile, and `src/utils/resample.py` (the windowed-sinc resampling of `torchaudio.functional.resample`, same output) | No torchaudio wheel for torch 2.14 |

## Results on trn2.3xlarge

WaveFit-3 (`configs/model/wavefit-3.yaml`), bf16 autocast, segments of 36,000 samples,
fixed synthetic batch (random audio), `scripts/neuron_bench.py`. Median of 50 steps after
10 warm-up steps unless noted.

| Step | `NEURON_LOGICAL_NC_CONFIG` | NeuronCores | Batch per core | Step time | Samples/s per chip | Device memory per core, peak | Loss, first → last step |
|---|---|---|---|---|---|---|---|
| Generator losses only (`--mode g`) | 1 | 8, data parallel | 5 | 432.4 ms | **92.3** | 8.6 of 12 GiB | 9.36 → 5.74 |
| Full GAN step (`--mode gd`) | 1 | 8, data parallel | 5 | 1146.0 ms | **34.9** | 9.6 of 12 GiB | 10.43 → 6.71 |
| Generator losses only (`--mode g`) | 2 | 4, data parallel | 5 | 297.3 ms | 67.2 | 8.4 of 24 GiB | 9.36 → 6.09 |
| Full GAN step (`--mode gd`) | 2 | 4, data parallel | 5 | 1744.5 ms | 11.5 | 10.2 of 24 GiB | 10.43 → 7.73 |
| Generator losses only (`--mode g`) | 1 | 1 | 5 | 387.5 ms | — | | 9.36 → 6.72 (20 steps) |
| Full GAN step (`--mode gd`) | 1 | 1 | 5 | 1065.4 ms | — | | 10.43 → 7.74 (20 steps) |
| Generator losses only (`--mode g`) | 2 | 1 | 5 | 294.1 ms | — | | 9.36 → 7.02 (20 steps) |
| Full GAN step (`--mode gd`) | 2 | 1 | 5 | 1743.4 ms | — | | 10.43 → 7.75 (20 steps) |

"Batch per core" is the batch of one NeuronCore. With data parallelism, one step processes
the batch per core times the number of cores: 40 samples on 8 cores and 20 on 4 cores at batch
5 per core (`trainer.batch_size=40` and `20` in `src/train.py`, the global batch). The
gradients are averaged over the cores, so each step is one update with that global batch.
Samples/s per chip is the global batch divided by the mean step time of the measured steps
(the "Step time" column is the median).

Device memory is the peak reported by `neuron-monitor` for one process (one core). The 1-core
rows are the median of 20 steps after 3 warm-up steps. Step-time breakdown of the 1-core full
GAN step with `NEURON_LOGICAL_NC_CONFIG=1`: generator forward (3 WaveFit iterations with the
discriminator terms of the loss) 229 ms, generator backward 528 ms, discriminator forward
47 ms and backward 240 ms, optimizer steps 21 ms. With a cold compile cache the first full
GAN step on one core compiles for about 13 minutes (`NEURON_LOGICAL_NC_CONFIG=1`) and 9
minutes (2); the generator-only step then reuses its graphs.

`src/train.py` itself on LibriTTS-R `dev-clean` (bf16, 60 steps, checkpoints and samples
written):
- 8 NeuronCores (`NEURON_LOGICAL_NC_CONFIG=1`), global batch 40: about 1.3 s per step after
  the warm-up (10 steps in 13 s), the validation loss of the generator going from 8.70 to
  8.29.
- One NeuronCore (`NEURON_LOGICAL_NC_CONFIG=2`), batch 5: about 1.7 s per step (10 steps in
  17 s), the generator loss going from 9.12 to 8.68, validation over 24 batches in 17 s.

## Known limitations

- Under `torch.no_grad`, the graphs of the generator DBlocks fail to compile (NCC_IIIT901 in
  neuronx-cc 2.29.40821). The smallest failing graph is the `conv1d_matmul` form of a 1x1
  convolution followed by a strided convolution, added to another strided convolution of the
  same input. Validation and `src/inference.py` therefore run the forward graphs of the
  training step with autograd recording, which costs device memory for the activations but no
  extra compile. With the default lowering of `F.conv1d` for those convolutions the no-grad
  graphs compile, but generation was slower (0.20 against 0.15 s per batch of 5).
- The full GAN step needs the NKI kernels. With `WAVEFIT_CONV_NKI=0` the grouped convolutions
  of the discriminator compile to one matmul per group, whose compile reached 44 GB of host
  memory before it was stopped (a `trn2.3xlarge` has 124 GB).
- Batch 10 per core instead of 5, with `NEURON_LOGICAL_NC_CONFIG=2` on 4 cores: slower per
  sample with the generator losses only (51.4 against 63.4 samples/s), faster for the full GAN
  step (13.4 against 11.3 samples/s, still well below the 34.9 of `NEURON_LOGICAL_NC_CONFIG=1`
  at batch 5). Both pairs were measured before the faster gradient all-reduce. With
  `NEURON_LOGICAL_NC_CONFIG=1` it was not tried: batch 5 already peaks at 8.6 and 9.6 of the
  12 GiB per core.
- The optimizer steps run uncompiled (12 ms of the 388 ms generator-only step on one core).
  `torch.compile` of `AdamW.step`, with the learning rate as a device tensor, compiles in about
  a minute but was not faster (13.4 against 12.2 ms).
- The input-channel cap of the merged discriminator convolutions (`max_cin` in
  `src/utils/neuron_conv_nki.py`, per `NEURON_LOGICAL_NC_CONFIG`) is the fastest value
  measured. Earlier in development (SDK 2.34.0), larger caps made the nkilib convolution
  kernel return wrong values (4096 input channels with `NEURON_LOGICAL_NC_CONFIG=2`, 1024 with
  1; the full GAN step diverged to an infinite loss). With SDK 2.34.1 and the current code,
  `scripts/neuron_conv_check.py` passes with caps up to 4096 with `NEURON_LOGICAL_NC_CONFIG=2`
  and 1024 with 1. Run it after changing the SDK, `NEURON_LOGICAL_NC_CONFIG` or the model
  configuration (see "Benchmarks").
- Data parallel over the 8 cores of `NEURON_LOGICAL_NC_CONFIG=1`: the step is 12 % (generator
  losses only) and 8 % (full GAN step) longer than on one core alone. Of this, 0 to 5 % is
  the shared chip (8 independent single-core runs at the same time) and 5 to 6 ms per model
  is the gradient all-reduce itself; the rest has not been profiled. With the 4 cores of
  `NEURON_LOGICAL_NC_CONFIG=2` the step is at most 1.1 % longer than on one core.
- The validation on Neuron excludes the last incomplete test batch (fixed shapes).

# Requirements

- Python 3.8.10 or later
- PyTorch 2.1 or later

## Building a training environment

To simplify setting up the training environment, I recommend to use container systems like `Docker` or `Singularity` instead of installing dependencies on each GPU machine. Below are the steps for creating `Singularity` containers. 

All example scripts are stored at the [container](container/) folder.

### 1. Install Singularity

Install the latest Singularity by following the official instruction.
- https://docs.sylabs.io/guides/main/user-guide/quick_start.html#quick-installation-steps

### 2. Create a Singularity image file

Create (build) a Singularity image file with a definition file.
```bash
singularity build --fakeroot wavefit.sif wavefit.def
```

** NOTE: You might need to change NVIDIA base image in the definition file to match your GPU machine.

Now, you obtained a container file for training and inference of WaveFit.

## Setting a WandB account for logging

The training code also requires a Weights & Biases account to log the training outputs and demos. 
Please create an account and follow the instruction.

Once you create your WandB account,
you can obtain the API key from https://wandb.ai/authorize after logging in to your account.
And then, the API key can be passed as an environment variable `WANDB_API_KEY` to a training job
for logging training information.

```bash
$ WANDB_API_KEY="12345x6789y..."
```

# Model architectures

This repository provides two generator architectures, selectable through the `model=` Hydra config.

| Config | Class | Generator |
| --- | --- | --- |
| `wavefit-3` | `WaveFit` | WaveGrad-style U-Net, shared across all iteration steps and conditioned on a step embedding [1] |
| `wavefit-3_mem-efficient` | `WaveFit` | WaveFit with memory-efficient architecture in Miipher-2 [3] |
| `wavefit-next-3` | `WaveFitNeXt` | `WaveNeXt`[4]-style ConvNeXt stack (no iSTFT layer, no hierarchical up-sampling), one **independent** sub-model per iteration step [6] |

`GAN-WaveNeXt2` follows the same fixed-point iteration / residual-prediction training scheme as `WaveFit`.
But there are two key differences that trade model size for speed:
- Each step is handled by its own generator instead of one generator shared across steps,
following the sub-modeling idea of [5]. Because of this, the total generator size grows linearly with `num_iteration`
  (roughly 14.6M parameters per step with the default `generator_args`, within ~3% of the ~15M/step
  scaling reported in Table 1 of the WaveNeXt2 paper [6]).
- The generator itself runs entirely at the mel-frame rate and reshapes a per-frame linear projection into
  raw audio, which is far cheaper than `WaveFit`'s hierarchical WaveGrad-style up-sampling.
- [Minor difference] : Unlike `WaveFit`, iteration starts from silence rather than noise, and no gain-adjustment module is used.

## Model size and computational cost

Parameter count and FLOPs measured on 1s of audio @ 24kHz
(via [scripts/compare_model.py](scripts/compare_model.py)):

| Model | FLOPs / sec of audio | Total params (`3 iter`) |
| --- | :---: | :---: |
| `WaveFit` | 204.64 G | 15.51 M |
| `WaveFitNeXt` (GAN-WaveNeXt2) | 7.30 G | 45.75 M |

`WaveFitNeXt` uses one **independent** sub-model per iteration step, so its total
parameter count scales linearly with `num_iteration`, while `WaveFit` shares a single
generator across all steps. In exchange, `WaveFitNeXt` requires roughly **28x fewer
FLOPs per iteration** thanks to its mel-frame-rate ConvNeXt stack.


# Training

## Training from scratch

In this repository, all the training parameters are configured by `Hydra`,
allowing them to be set as command-line arguments.

The following is an example of a job script for training using the LibriTTS dataset.
```bash
ROOT_DIR="/path/to/this/repository/"
DATASET_DIR="/path/to/LibriTTS/"
CONTAINER_PATH="/path/to/wavefit.sif"
TRAIN_DIRS=${DATASET_DIR}/train-clean-100/,${DATASET_DIR}/train-clean-360/
TEST_DIRS=${DATASET_DIR}/test-clean/

WANDB_API_KEY="12345x6789y..."
PORT=12345
JOB_ID="job_name"
OUTPUT_DIR=${ROOT_DIR}/output/${MODEL}/${JOB_ID}/

MODEL="wavefit-3"
# MODEL="wavefit-3_mem-efficient"  #  <- Memory-efficient architecture
# MODEL="wavefit-next-3"          #  <- GAN-WaveNeXt2, see "Model architectures" above

BATCH_SIZE=512   # This must be a multiple of GPU number. Please adjust to your environment.
NUM_WORKERS=8

mkdir -p ${OUTPUT_DIR}

# Execution
singularity exec --nv --pwd $ROOT_DIR -B $ROOT_DIR -B $DATASET_DIR \
    --env MASTER_PORT=${PORT} --env WANDB_API_KEY=$WANDB_API_KEY \
    ${CONTAINER_PATH} \
torchrun --nproc_per_node gpu ${ROOT_DIR}/src/train.py \
    model=${MODEL} \
    data.train.dir_list=[${TRAIN_DIRS}] data.test.dir_list=[${TEST_DIRS}] \
    trainer.output_dir=${OUTPUT_DIR} \
    trainer.batch_size=${BATCH_SIZE} \
    trainer.num_workers=${NUM_WORKERS} \
    trainer.logger.project_name=${MODEL} \
    trainer.logger.run_name=job-${JOB_ID}
```
** Please note that the dataset directories are provided as lists.

## Resume training from a checkpoint

While training, checkpoints (state_dict) of models, optimizers and schedulers are saved under the output directory specified in the configuration as follows.
```
output_dir/
├─ ckpt/
│  ├─ latest/
│  │  ├─ opt_d.pth
│  │  ├─ opt_g.pth
│  │  ├─ generator.pth
│  │  ├─ discriminator.pth
│  │  ├─ ...
```

By specifying the checkpoint directory, you can easily resume your training from the checkpoint.
```bash
CKPT_DIR="output_dir/ckpt/latest/"

# Execution
singularity exec --nv --pwd $ROOT_DIR -B $ROOT_DIR -B $DATASET_DIR \
    --env MASTER_PORT=${PORT} --env WANDB_API_KEY=$WANDB_API_KEY \
    ${CONTAINER_PATH} \
torchrun --nproc_per_node gpu ${ROOT_DIR}/src/train.py trainer.ckpt_dir=${CKPT_DIR}
```

### Overrides of parameters

When resuming training, you might want to override some configuration parameters.
To achieve this, in my implementation, only the specified parameters in job scripts will override the configuration from the checkpoint directory.

For example, in the following case, the checkpoint will be loaded from `CKPT_DIR`,
but the training outputs will be saved under `OUTPUT_DIR`.
```bash
CKPT_DIR="output_dir/ckpt/latest/"
OUTPUT_DIR="another/directory/"

# Execution
singularity exec --nv --pwd $ROOT_DIR -B $ROOT_DIR -B $DATASET_DIR \
    --env MASTER_PORT=${PORT} --env WANDB_API_KEY=$WANDB_API_KEY \
    ${CONTAINER_PATH} \
torchrun --nproc_per_node gpu ${ROOT_DIR}/src/train.py \
    trainer.ckpt_dir=${CKPT_DIR} \
    trainer.output_dir=${OUTPUT_DIR}
```

# Inference

Using pre-trained WaveFit models, you can perform inference with audio signals as input
(e.g. for evaluation).

The [`inference.py`](src/inference.py) perform inference for all of audio files in a target directory.
To check other options for the script, please use `-h` option.

```bash
CKPT_DIR="output_dir/ckpt/latest/"
AUDIO_DIR="path/to/target/speech/directory/"

singularity exec --nv --pwd $ROOT_DIR -B $ROOT_DIR -B $AUDIO_DIR \
    --env MASTER_PORT=${PORT} \
    ${CONTAINER_PATH} \
torchrun --nproc_per_node gpu --master_port ${PORT} \
${ROOT_DIR}/src/inference.py \
    --ckpt-dir ${CKPT_DIR} \
    --input-audio-dir ${AUDIO_DIR} \
    --output-dir ${OUTPUT_DIR}
```

# 🤔 Unclear points in the implementation

## 1. Parameter size of generator

WaveFit uses "WaveGrad Base model"[2] as a generator.
But the two paper reported different parameter sizes for the same generator.

- WaveGrad paper -> 15 millions
- WaveFit paper -> 13.8 millions

In order to implement the model as faithfully as possible to the original, I checked the parameter size of the implemented model, but I noticed that there're ambiguities in the architecture even in the WaveGrad paper.
The most unclear part is the Downsample module within the downsampling block (DBlock).

In the paper, it is written that the DBlock is implemented as a convolutional layer with a stride of a downsampling factor.
Naively thinking, to perform only downsampling, using a `kernel_size=3` setting should suffice, and in this case, the parameter size turned out as follows.

- 15.12 millions (kernel_size = 3)

This size is (supposedly) as reported in the WaveGrad paper, and I believe it has been implemented faithfully.
However, personally, I found it unsettling that when the downsampling factor exceeds 3, regions not covered by the convolution arise due to the stride exceeding the kernel size.
Therefore, I recalculated the `kernel_size` as follows, which resulted in a slightly larger parameter size.

- 15.51 millions (kernel_size = down_factor // 2 * 2 + 1)

Regarding the parameter size reported in the WaveFit paper, I was unable to reproduce it, so the details of the implementation remain unclear to me.

## 2. Step condition (positional embedding)

Similar to WaveGrad, the generator loop in WaveFit is conditioned on each step number (eq.15).
However, while WaveGrad, as a diffusion model, is conditioned on continuous coefficients obtained from the noise scheduler, WaveFit has a fixed step number even during training, resulting in discrete conditioning.

Assuming that WaveFit also utilizes Transformer's sinusoidal positional embedding for conditioning, I designed the embedding computation by setting the position coefficients for each step against the total number of steps $T$ as follows:
```python
T = 3
scale = 5000.
pos = torch.linspace(0., scale, T)
# e.g. WaveFit-5 case
# pos = [0., 1250., 2500., 3750., 5000.]
```
The scale value of 5000 was referenced from the WaveGrad paper.

The positional embeddings calculated from these coefficients are fixed vectors, so they can be precomputed.

## 3. Gain adjustment

In WaveFit iteration, the power of estimated signals are adjusted by the gain adjustment function
with a power spectrogram computed from an input mel-spectrogram (Sec.4.1).
In the paper, it is stated that the gain adjustment is calculated using the power of the estimated spectrogram $P_z$ and the input (pseudo) spectrogram $P_c$ according to the following formula.
```math
y_t = (P_c / (P_z + 10^{-8}))z_t
```
However, from my understanding, since the signal amplitude is proportional to the square root of the power ratio, it should actually be implemented as follows. Without this adjustment, the model will not learn correctly.
```math
y_t = \sqrt{(P_c / (P_z + 10^{-8}))}z_t
```

## 4. Optimizer of training

In the WaveFit paper, it states that the same optimizer settings as WaveGrad were used, but I could not find a description of that in the WaveGrad paper. Therefore, I referred to the following paper to configure the learning rate.
- "Noise Level Limited Sub-Modeling for Diffusion Probabilistic Vocoders", Okamoto et al., 2021

Additionally, based on insights into stability in GAN training, I have incorporated the following techniques.
- Gradient clipping
- Learning rate warm-up
- Learning rate decaying

## 5. GAN-WaveNeXt2 (WaveFitNeXt) architecture

The implementation of `GAN-WaveNeXt2` here follows [6], which left several architectural details unspecified. The followings show what's still an assumption:

- **Merging of STFT and Mel spectrogram** ([6], Sec.3.1): the previous sub-model's waveform is transformed with a centered, Hann-windowed STFT, truncated along time to match the mel-spectrogram's frame count. The *real* and *imaginary* parts of the complex spectrogram are then concatenated — the full real part together with the imaginary part **excluding its DC and Nyquist bins** — giving `n_fft` conditioning channels per frame.
This STFT spectrogram is fed into WaveNeXt-based generator along with Mel-spectrogram input.
Since the details of these merging methods are not well documented, this repository performs concatenation in the channel dimension and projection collectively using a convolution layer with kernel size of 3.
- **Parameter size of WaveFitNeXt**: [6] does not state the ConvNeXt
  channel/expansion sizes, so `hidden_dim=512` / `intermediate_dim=1536` (`Vocos`-scale) are still an assumption. With `num_layers=8`, this implementation lands at ~15.25M
  parameters per sub-model, which is still different from the parameter size described in the paper (14.96M).

# References

1. "WaveFit: An Iterative and Non-autoregressive Neural Vocoder based on Fixed-Point Iteration", Y. Koizumi et al., IEEE SLT, 2022
1. "WaveGrad: Estimating Gradients for Waveform Generation", N. Chen et al., ICLR, 2021
1. "Miipher-2: A Universal Speech Restoration Model for Million-Hour Scale Data Restoration", S. Karita et al., 2025
1. "WaveNeXt: ConvNeXt-based fast neural vocoder without iSTFT layer", T. Okamoto et al., IEEE ASRU, 2023
1. "Noise Level Limited Sub-Modeling for Diffusion Probabilistic Vocoders", T. Okamoto et al., ICASSP, 2021
1. "WaveNeXt 2: ConvNeXt-Based Fast Neural Vocoders With Residual Denoising and Sub-Modeling for GAN and Diffusion Models", W. Zhou et al., arXiv:2605.25506, 2026