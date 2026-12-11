<h1 align="center"><img src="docs/title.svg" width="940" alt="InfoFlowTalk: Adaptive Information Flow for 3D Talking Head Conversations"></h1>
<p align="center"><strong>AAAI 2027</strong></p>

<p align="center">
  <a href="#environment">Environment</a> ·
  <a href="#dataset-and-checkpoint">Dataset and checkpoint</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#testing">Testing</a>
</p>

<p align="center"><a href="docs/overview.png"><img src="docs/overview.png" width="100%" alt="InfoFlowTalk model architecture"></a></p>

## Environment

Run these commands from the repository root. This example uses Linux, Python 3.9 and CUDA 11.3.

```bash
conda create -n infoflowtalk python=3.9 -y
conda activate infoflowtalk
python -m pip install torch==1.12.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r requirements.txt
```

For CPU, install the [PyTorch 1.12.1 CPU build](https://pytorch.org/get-started/previous-versions/#v1121) and use `--device cpu` in the commands below.

## Dataset and checkpoint

1. Download `test.zip` (in-domain) or `ood.zip` (unseen speakers) from the [DualTalk dataset](https://huggingface.co/datasets/ZiqiaoPeng/DualTalk_Dataset/tree/main). Extract the WAV and NPZ files directly into `data/test/` or `data/ood/`. Keep their original filenames.
2. Place your trained InfoFlowTalk checkpoint in [`ckpt/`](ckpt/). The examples use `ckpt/InfoFlowTalk.pth`. If your file has a different name, use that path with `--checkpoint`.
3. The first inference run downloads the [Wav2Vec2 speech encoder](https://huggingface.co/facebook/wav2vec2-large-960h-lv60-self). To use a local copy, add `--wav2vec-name /path/to/wav2vec2`.

```text
ckpt/
└── InfoFlowTalk.pth
data/
└── test/
    ├── <clip>_speaker1.wav
    ├── <clip>_speaker1.npz
    ├── <clip>_speaker2.wav
    └── <clip>_speaker2.npz
```

## Inference

Generate a preview for two targets using both speakers’ audio and the partner’s motion.

```bash
python test.py --checkpoint ckpt/InfoFlowTalk.pth \
  --data-dir data/test --output-dir outputs/preview --device cuda:0 --limit 2
```

Each `outputs/preview/<clip>_speakerN.npy` contains the target’s predicted motion at 25 FPS. Each frame has 50 expression, 3 jaw and 3 head-pose coefficients. Omit `--limit 2` to process the whole split. Use a fresh output directory for each run.

## Testing

**Check the installation.** The offline tests use synthetic inputs and weights.

```bash
python -m unittest discover -s tests -v
```

**Evaluate on DualTalk.** Run the full test split with ground-truth motion for both speakers.

```bash
python test.py --checkpoint ckpt/InfoFlowTalk.pth \
  --data-dir data/test --output-dir outputs/test --device cuda:0 --evaluate
```

The scores are saved to `outputs/test/metrics.json`. For unseen speakers, change `data/test` to `data/ood` and `outputs/test` to `outputs/ood`.
