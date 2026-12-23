<h1 align="center">
Multi-Vector Representation Learning with Coding<br>
Rate Reduction for Natural Language-Guided<br>
Cross-View Geo-localization
</h1>

<p align="center">
  <b>Jiacheng Lin, Bingqi Hu, Wei Yang, Guanci Yang, Ji Xu, Puhong Duan, Renwei Dian</b>
</p>s

<p align="center">
  <a href="https://doi.org/10.1109/tcsvt.2026.3758433">
    <img src="https://img.shields.io/badge/IEEE%20TCSVT-2026-00629B?logo=ieee&logoColor=white" alt="IEEE TCSVT 2026">
  </a>
  <img src="https://img.shields.io/badge/PyTorch-2.4.0-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.4.0">
  <img src="https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white" alt="Python 3.9">
</p>

<p align="justify">
  MVR-CR² retrieves geographic locations from natural language scene descriptions. CRMVR learns complementary multi-vector visual features with coding rate reduction, and MSCMA aligns visual and textual slots for fine-grained cross-modal matching.
</p>

<p align="center">
  <img src="image/image.png" alt="Illustration of the proposed MVR-CR²" width="85%">
</p>
<p align="center"><i>Overview of MVR-CR²: CRMVR multi-vector visual representation and MSCMA slot-level alignment.</i></p>

---

## Install

```bash
conda create -n CVG-Text python=3.9 -y
conda activate CVG-Text
pip install -r requirements.txt
```

## Data

Set `data.root` in `config/common.yaml`. Expected layout:

```text
{root}/
├── annotation/
│   ├── {City}/train.json
│   ├── {City}/test.json
│   ├── {City}-photos/train.json
│   └── {City}-photos/test.json
└── mnt/hwfile/opendatalab/air/linhonglin/CVG-text/reference/
    ├── {City}-OSM/
    ├── {City}-satellite/
    ├── {City}-photos-OSM/
    └── {City}-photos-satellite/
```

Each experiment has its own config:

| Config | City | Image |
|---|---|---|
| `newyork_sat` | NewYork | Satellite |
| `newyork_osm` | NewYork | OSM |
| `brisbane_sat` | Brisbane | Satellite |
| `brisbane_osm` | Brisbane | OSM |
| `tokyo_sat` | Tokyo | Satellite |
| `tokyo_osm` | Tokyo | OSM |

## Train

```bash
# Example: NewYork satellite
python finetune.py --config newyork_sat --nproc 1

# Other experiments
# python finetune.py --config newyork_osm --nproc 1
# python finetune.py --config brisbane_sat --nproc 1
# python finetune.py --config brisbane_osm --nproc 1
# python finetune.py --config tokyo_sat --nproc 1
# python finetune.py --config tokyo_osm --nproc 1
```

`--nproc` is the number of GPUs. Use `bash train.sh` for the same example.

## Evaluate

Released weights are in `checkpoints/`.

```bash
# Example: NewYork satellite
python zeroshot.py --config newyork_sat \
  --checkpoint checkpoints/mcr2_slots_long_model_NewYork-mixed_1e-05_64_sat_a1.0_L32_s8_epoch34_51.33.pth

bash eval_best_pth.sh
```

Reported Overall R@1 on the mixed test split:

| Split | NewYork | Brisbane | Tokyo |
|:---|---:|---:|---:|
| OSM | 59.17 | 47.33 | 37.00 |
| Satellite | 51.33 | 45.83 | 36.92 |

## Code layout

| Path | Role |
|:---|:---|
| `finetune.py` | Training |
| `zeroshot.py` | Evaluation |
| `dataset.py` | Image-text dataset |
| `config/` | Shared paths and six experiment yaml files |
| `model/` | CLIP loader, CRMVR, MSCMA slots |
| `utils/` | Train loss and retrieval metrics |
| `checkpoints/` | Released weights |
| `image/` | Method figure |

## Citation

If you find this work useful, please cite:

```bibtex
@article{lin2026multi,
  title={Multi-vector representation learning with coding rate reduction for natural language-guided cross-view geo-localization},
  author={Lin, Jiacheng and Hu, Bingqi and Yang, Wei and Yang, Guanci and Xu, Ji and Duan, Puhong and Dian, Renwei},
  journal={IEEE Transactions on Circuits and Systems for Video Technology},
  year={2026},
  publisher={IEEE}
}
```
