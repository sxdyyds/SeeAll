# SeeAll: Spatial gated linear attention for lightweight image super-resolution
Paper Link: https://doi.org/10.1016/j.neucom.2026.135274
## Abstract

Lightweight image super-resolution requires efficient deployment on edge devices under strict computational constraints while accurately modeling long-range dependencies. Linear attention retains the global dependency modeling capability of Transformers while maintaining linear computational complexity. However, vanilla linear attention suffers from reduced spatial discriminability due to the non-injective nature of its kernel function, making it difficult to directly apply to super-resolution tasks that require high-fidelity detail reconstruction. To address this issue, we propose Spatial Gated Linear Attention (SGLA), which employs a spatial-aware attention score calculation strategy and a gating mechanism to assign higher relevance weights to locally continuous regions. Furthermore, we introduce a Mixture of Detail Enhancement Expert (MoDEE), which utilizes cross-aggregation blocks to fuse spatial and frequency information for detail enhancement. Extensive experiments demonstrate that the proposed SeeAll family achieves superior performance against state-of-the-art CNN, Transformer, and Mamba-based methods while maintaining the lowest FLOPs among comparable-performance approaches.![Figure_1](./figs/Figure_1.png)

## Network architecture

Overall:

![Figure_2](./figs/Figure_2.png)

SGLA:

![Figure_2](./figs/Figure_3.png)

MoDEE:

![Figure_2](./figs/Figure_4.png)

## Installation

```python
git clone https://github.com/sxdyyds/SeeAll.git
cd SeeAll
conda create --name SeeAll python=3.8
conda activate SeeAll
pip install -r requirements.txt

# Install BasicSR
python setup.py develop
```

You can also refer to this [INSTALL.md](https://github.com/XPixelGroup/BasicSR/blob/master/docs/INSTALL.md) for installation

## Data Preparation

Please refer to: [BasicSR/docs/DatasetPreparation.md at master · XPixelGroup/BasicSR](https://github.com/XPixelGroup/BasicSR/blob/master/docs/DatasetPreparation.md).

## Training

- Run the following commands for training:

```python
# T
python basicsr/train.py -opt options/super_resolution/train/train_SeemoRe16_d32n4_X2.yml
python basicsr/train.py -opt options/super_resolution/train/train_SeemoRe16_d32n4_X3.yml
python basicsr/train.py -opt options/super_resolution/train/train_SeemoRe16_d32n4_X4.yml

# L
python basicsr/train.py -opt options/super_resolution/train/train_SeemoRe16_d48n6_X2.yml
python basicsr/train.py -opt options/super_resolution/train/train_SeemoRe16_d48n6_X3.yml
python basicsr/train.py -opt options/super_resolution/train/train_SeemoRe16_d48n6_X4.yml
```

## Testing

- Download the pretrained models (pretrain_models_X.zip).
- Download the testing dataset.
- Run the following commands:

```python
python basicsr/test.py -opt options/super_resolution/test/test_SeemoRe16_T_X4.yml
python basicsr/test.py -opt options/super_resolution/test/test_SeemoRe16_L_X4.yml
```

- The test results will be in './results'.

## Visulization and Pretrained Models

[https://drive.google.com/drive/folders/1xraPzwQCVMffZdkoVnZ9rLi6dP6RNfY8?usp=sharing](https://drive.google.com/drive/folders/1vYapMzuWJFIts5NM2hMfs8bsnEKQeyYn?usp=sharing)

## Results

### Quantitative Comparisons

![Table1](./figs/Table1.png)

### Qualitative Comparisons

![Q1](./figs/Q1.png)

![Q2](./figs/Q2.png)

## Citation

If you find this repository helpful, you may cite:

```tex
@article{CONG2026135274,
title = {SeeAll: Spatial gated linear attention for lightweight image super-resolution},
journal = {Neurocomputing},
pages = {135274},
year = {2026},
issn = {0925-2312},
doi = {https://doi.org/10.1016/j.neucom.2026.135274},
url = {https://www.sciencedirect.com/science/article/pii/S092523122602672X},
author = {Yizhi Cong and Ying Zhao and Haoran Zhu and Hairui Ren},
keywords = {Lightweight image super-resolution, Linear attention, Mixture-of-experts},
abstract = {Lightweight image super-resolution requires efficient deployment on edge devices under strict computational constraints while accurately modeling long-range dependencies. Linear attention retains the global dependency modeling capability of Transformers while maintaining linear computational complexity. However, vanilla linear attention suffers from reduced spatial discriminability due to the non-injective nature of its kernel function, making it difficult to directly apply to super-resolution tasks that require high-fidelity detail reconstruction. To address this issue, we propose Spatial Gated Linear Attention (SGLA), which employs a spatial-aware attention score calculation strategy and a gating mechanism to assign higher relevance weights to locally continuous regions. Furthermore, we introduce a Mixture of Detail Enhancement Expert (MoDEE), which utilizes cross-aggregation blocks to fuse spatial and frequency information for detail enhancement. Extensive experiments demonstrate that the proposed SeeAll family achieves superior performance against state-of-the-art CNN, Transformer, and Mamba-based methods while maintaining the lowest FLOPs among comparable-performance approaches. The code is available at https://github.com/sxdyyds/SeeAll.}
}
```

**Acknowledgment:** This code is based on the [BasicSR](https://github.com/xinntao/BasicSR) toolbox.
