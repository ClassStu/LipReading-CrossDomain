# OpenLip-DG

OpenLip-DG 是一个面向跨域唇语识别研究的轻量级开源示例项目。项目提供了一个干净的 PyTorch 算法骨架，用于展示中文唇读任务中的两类核心思路：

- 多尺度中间层监督：在 Conformer 编码器中间层加入 InterCTC 辅助头，为浅层网络提供更短的监督路径。
- Enc-Only GRL 对抗解耦：只在编码器输出处接入说话人判别器和梯度反转层，降低说话人身份特征对唇动语义表征的干扰。

本仓库是论文成果展示版，不包含私有数据、训练权重、内部路径、Web 系统密钥或完整工程代码。

## Highlights

- 轻量 3D CNN + Conformer 唇语识别模型。
- 支持 CTC 主损失和多层 InterCTC 辅助损失。
- 支持说话人对抗训练的 Gradient Reversal Layer。
- 提供 CSV manifest 数据接口、CER 指标、贪婪 CTC 解码。
- 提供一个依赖较少的视频 ROI 裁剪 demo，实际实验可替换为人脸关键点/RetinaFace/MediaPipe 等方案。
- 提供合成数据冒烟测试，可在无真实数据时验证模型前向和反向传播。

## Project Structure

```text
openlip-dg/
├── configs/
│   └── cmlr_demo.yaml
├── data/
│   └── manifest.example.csv
├── docs/
│   └── PUBLIC_RELEASE_CHECKLIST.md
├── openlip_dg/
│   ├── data/
│   ├── models/
│   ├── preprocess/
│   └── utils/
├── scripts/
│   ├── evaluate_manifest.py
│   ├── preprocess_video.py
│   ├── smoke_test.py
│   └── train_manifest.py
├── LICENSE
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/yourname/openlip-dg.git
cd openlip-dg
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Quick Start

Run a synthetic smoke test:

```bash
python scripts/smoke_test.py --config configs/cmlr_demo.yaml
```

Expected output is similar to:

```text
ok {'loss': ..., 'ctc': ..., 'aux': ..., 'speaker': ...}
```

## Data Format

The training script expects preprocessed lip ROI arrays saved as `.npy` files. Each file should have one of the following shapes:

- `[T, H, W]` for grayscale lip crops.
- `[T, H, W, C]` for channel-last crops.

The manifest is a CSV file:

```csv
video_path,text,speaker_id
roi_samples/sample_0001.npy,明天下午两点开会,0
roi_samples/sample_0002.npy,欢迎使用唇语识别系统,1
```

`speaker_id` is optional. When present, it is used by the adversarial speaker branch.

To create a demo ROI file from a video:

```bash
python scripts/preprocess_video.py input.mp4 data/roi_samples/input.npy
```

The built-in cropper is intentionally simple and dependency-light. For real experiments, replace it with a landmark-aligned mouth ROI pipeline.

You can also generate random toy data for local code checks:

```bash
python scripts/make_toy_data.py --manifest data/manifest.toy.csv
```

## Training

Edit `configs/cmlr_demo.yaml`, then run:

```bash
python scripts/train_manifest.py \
  --config configs/cmlr_demo.yaml \
  --output outputs/demo_model.pt
```

The training loss is:

```text
L = L_ctc + sum_l alpha_l * L_inter_ctc_l + lambda_spk * L_speaker
```

Auxiliary weights use a decreasing schedule, so shallower layers receive stronger supervision:

```text
alpha_l = base_weight * decay ^ rank(l)
```

For the GRL branch, `grl_warmup_epochs` can be used to train the recognition path first and enable adversarial pressure later.

## Evaluation

```bash
python scripts/evaluate_manifest.py \
  --checkpoint outputs/demo_model.pt \
  --manifest data/manifest.example.csv
```

The script reports character error rate (CER) and prints several reference/prediction pairs.

## Research Notes

This public version corresponds to a minimal implementation of the following ideas:

- Deep supervision for lip-reading sequence modeling: CTC supervision is applied not only at the final encoder layer, but also at intermediate layers.
- Dynamic auxiliary weighting: early layers are encouraged to learn useful temporal alignment without over-constraining deeper semantic layers.
- Encoder-only adversarial disentanglement: speaker identity suppression is limited to the visual encoder, while the decoder/CTC prediction path remains focused on recognition.

The code is designed for clarity and demonstration. It is not a drop-in replacement for a production lip-reading system.

## What Is Not Included

- No private datasets or labels.
- No pretrained checkpoints.
- No internal experiment logs or cluster configuration.
- No database, Web service, or deployment secrets.
- No vendored third-party face detection repository.

## Citation

If this repository is useful, please cite the thesis/project it accompanies:

```bibtex
@mastersthesis{gao2026openlipdg,
  title  = {Research on Lip-Reading Models and Training Strategies for Optimized Generalization Performance},
  author = {Gao, Zhijin},
  school = {Beijing University of Posts and Telecommunications},
  year   = {2026}
}
```
