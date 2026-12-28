# [Hierarchical Spatial Proximity Reasoning for Vision-and-Language Navigation](https://arxiv.org/abs/2403.11541)

![framework](files/teaser.png)

## Requirements

1. Install Python 3.8 and PyTorch 1.7.1.

```bash
conda create --name hspr python=3.8.5
conda activate hspr
conda install pytorch==1.7.1 torchvision==0.8.2 torchaudio==0.7.2 cudatoolkit=11.0 -c pytorch
pip install -r requirements.txt
```

2. Install the [Matterport3D Simulator](https://github.com/peteanderson80/Matterport3DSimulator) and run the following command from the repository root.

```bash
export PYTHONPATH="$PWD/Matterport3DSimulator/build:${PYTHONPATH:-}"
```

3. Download the annotations and features from the [DUET Dropbox folder](https://www.dropbox.com/scl/fo/4iaw2ii2z2iupu0yn4tqh/AJutXWSGTtjBFYXnxr-4YQw?rlkey=88khaszmvhybxleyv0a9bulyn&e=1&dl=0) to `datasets/` and the [environment labels](https://pan.baidu.com/s/1MbS43QQkqtDBPWZ-hr5Uqg?pwd=23r7) to `datasets/labels/`.

4. Download the pretrained LXMERT weights.

```bash
mkdir -p datasets/pretrained/LXMERT
wget -nc https://nlp.cs.unc.edu/data/model_LXRT.pth -P datasets/pretrained/LXMERT
```

## Pretraining

For SOON, R2R or R4R, use `run_soon.sh`, `run_r2r.sh` or `run_r4r.sh` in both stages and adjust the checkpoint path accordingly.

```bash
cd pretrain_auxiliary_src
OUTPUT_DIR=../datasets/REVERIE/exprs_map/pretrain bash run_reverie.sh
cd ..
```

## Fine-tuning & Evaluation

```bash
cd reasoning_nav_src
PRETRAINED=../datasets/REVERIE/exprs_map/pretrain/ckpts/model_step_100000.pt bash scripts/run_reverie.sh train
bash scripts/run_reverie.sh eval
```
