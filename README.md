# Fourier Angle Alignment
**[CVPR 2026]** Official implementation of *Fourier Angle Alignment for Oriented Object Detection in Remote Sensing*

The paper is available at [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2026/html/Gu_Fourier_Angle_Alignment_for_Oriented_Object_Detection_in_Remote_Sensing_CVPR_2026_paper.html) and [arXiv](https://arxiv.org/abs/2602.23790).

Interested readers are also referred to a [Note](https://zhuanlan.zhihu.com/p/2022009702469435961) about this work in Zhihu.

## 📰 Abstract
In remote sensing rotated object detection, mainstream methods suffer from two bottlenecks, directional incoherence at detector neck and task conflict at detecting head. Ulitising fourier rotation equivariance, we introduce **Fourier Angle Alignment**, which analyses angle information through frequency spectrum and aligns the main direction to a certain orientation. Then we propose two plug and play modules : **FAAFusion** and **FAA Head**. FAAFusion works at the detector neck, aligning the main direction of higher-level features to the lower-level features and then fusing them. FAA Head serves as a new detection head, which pre-aligns RoI features to a canonical angle and adds them to the original features before classification and regression. Experiments on DOTA-v1.0, DOTA-v1.5 and HRSC2016 show that our method can greatly improve previous work. Particularly, our method achieves new state-of-the-art results of 78.72% mAP on DOTA-v1.0 and 72.28% mAP on DOTA-v1.5 datasets with single scale training and testing, validating the efficacy of our approach in remote sensing object detection.

![FAA Overview](Method-FAA.png)

## 🛠️ Installation

MMRotate depends on [PyTorch](https://pytorch.org/), [MMCV](https://github.com/open-mmlab/mmcv) and [MMDetection](https://github.com/open-mmlab/mmdetection).
Below are quick steps for installation.
Please refer to [Install Guide](https://mmrotate.readthedocs.io/en/latest/install.html) for more detailed instruction.

```shell
conda create --name faa python=3.9 -y
conda activate faa
pip install torch==1.13.0+cu116 torchvision==0.14.0+cu116 torchaudio==0.13.0 --extra-index-url https://download.pytorch.org/whl/cu116
pip install -U openmim
mim install mmcv-full
mim install mmdet
git clone https://github.com/gcy0423/Fourier-Angle-Alignment.git
cd Fourier-Angle-Alignment
pip install -v -e .
pip install -r requirements.txt
```
Please see [get_started.md](docs/en/get_started.md) for the basic usage of MMRotate.

## 🚀 Results and Configs

Here we provide the configuration files for FAA applied to different baseline detectors.

### DOTA-v1.0
| Model |      mAP      | Angle | lr schd | Config | Download |
| :--- |:-------------:| :---: | :---: | :--- | :---: |
| Oriented R-CNN + FAA | 76.55 (+0.68) | le90 | 1x | [config](./configs/faa/oriented_rcnn_r50_fpn_1x_dota_le90_faa.py) | [checkpoint](https://pan.baidu.com/s/1eQ87OptAnN8jz6EF2g2s8A?pwd=3pyb) |
| LSKNet-S + FAA | 78.49 (+1.00) | le90 | 1x | [config](./configs/faa/lsk_s_fpn_1x_dota_le90_faa.py) | - |
| Strip R-CNN-S + FAA | 78.72 (+0.63) | le90 | 1x | [config](./configs/faa/strip_rcnn_s_fpn_1x_dota_le90_faa.py) | [checkpoint](https://pan.baidu.com/s/1qug56M98gjl0iBSc3U7mPw?pwd=hsqx) |

### DOTA-v1.5
| Model |      mAP      | Angle | lr schd | Config |
| :--- |:-------------:| :---: | :---: | :--- |
| Oriented R-CNN + FAA | 67.14 (+0.37) | le90 | 1x | [config](./configs/faa/oriented_rcnn_r50_fpn_1x_dota15_le90_faa.py) |
| LSKNet-S + FAA | 72.28 (+2.02) | le90 | 1x | [config](./configs/faa/lsk_s_fpn_1x_dota15_le90_faa.py) |
| Strip R-CNN-S + FAA | 71.57 (+1.73) | le90 | 1x | [config](./configs/faa/strip_rcnn_s_fpn_1x_dota15_le90_faa.py) |

### HRSC2016
| Model |    mAP(07)    |    mAP(12)    | Angle | lr schd | Config |
| :--- |:-------------:|:-------------:| :---: | :---: | :--- |
| Oriented R-CNN + FAA | 66.94 (+2.17) | 69.52 (+1.72) | le90 | 3x | [config](./configs/faa/oriented_rcnn_r50_fpn_3x_hrsc_le90_faa.py) |
| LSKNet-S + FAA | 70.74 (+1.96) | 74.71 (+2.34) | le90 | 3x | [config](./configs/faa/lsk_s_fpn_3x_hrsc_le90_faa.py) |
| Strip R-CNN-S + FAA | 70.41 (+1.23) | 72.99 (+0.43) | le90 | 3x | [config](./configs/faa/strip_rcnn_s_fpn_3x_hrsc_le90_faa.py) |

### FAA Head Only (DOTA-v1.0)

Specifically, we also provide the configurations that only apply the FAA Head.

| Model |      mAP      | Angle | lr schd | Config | Download |
| :--- |:-------------:| :---: | :---: | :--- | :---: |
| Oriented R-CNN + FAA Head | 76.18 (+0.31) | le90 | 1x | [config](./configs/faa/oriented_rcnn_r50_fpn_1x_dota_le90_faahead.py) | [checkpoint](https://pan.baidu.com/s/1ARPgBiQ9sKAZSsZFjMdVvg?pwd=2wm6) |
| LSKNet-S + FAA Head | 78.27 (+0.78) | le90 | 1x | [config](./configs/faa/lsk_s_fpn_1x_dota_le90_faahead.py) | [checkpoint](https://pan.baidu.com/s/1VuMQcn33I8SMY9oMDfZ4hg?pwd=vmk3) |
| Strip R-CNN-S + FAA Head | 78.52 (+0.43) | le90 | 1x | [config](./configs/faa/strip_rcnn_s_fpn_1x_dota_le90_faahead.py) | - |

## Optional CUDA inference

The [CUDA inference config](./configs/faa/oriented_rcnn_r50_fpn_1x_dota_le90_faa_cuda.py) runs Oriented R-CNN R50 with the existing DOTA-v1.0 FAA checkpoint. It accelerates per-channel Fourier direction estimation, rotation and patch aggregation. The original configs and training path are unchanged.

The fast path targets Linux, an NVIDIA SM 8.6 GPU, and FP32 inference with `model.eval()` and `torch.no_grad()`. We tested it on an RTX 3090 with PyTorch 1.13 and CUDA 11.6. The [backend](./mmrotate/models/necks/faa_cvpr_cuda_v8.py) compiles on first use and needs the CUDA driver, NVRTC and its builtins. The first eligible forward pass checks the results against the original implementation with zero tolerance. A compilation or comparison failure raises an error.

* **FAAFusion** accelerates the P3-to-P2 step for a single 1024 x 1024 image with 256 FPN channels, `m=7` and `c_mid=64`.
* **FAA Head** supports 1 to 4096 RoIs of shape `256 x 7 x 7` per call.

Each module uses the original implementation outside its supported input and device settings. Run the following commands from the repository root. The tests need no dataset or checkpoint. The GPU tests are skipped without Linux and an SM 8.6 GPU.

```bash
python -m unittest discover -s tests/test_models -p test_faa_cuda.py -v
```

To benchmark, set the DOTA paths in [dotav1.py](./configs/_base_/datasets/dotav1.py) and point `CHECKPOINT` to the Oriented R-CNN R50 FAA weights linked above. Use the same checkpoint, device and test images for both runs. The benchmark excludes the first five iterations.

```bash
CHECKPOINT=/path/to/oriented_rcnn_r50_faa.pth
BASE=configs/faa/oriented_rcnn_r50_fpn_1x_dota_le90_faa
for cfg in "$BASE.py" "${BASE}_cuda.py"; do
    CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.launch --nproc_per_node=1 \
        tools/analysis_tools/benchmark.py "$cfg" "$CHECKPOINT" \
        --max-iter 105 --repeat-num 3 --launcher pytorch
done
```

## 🧩 Plug and Play

Our proposed modules are designed to be lightweight and highly extensible. You can easily integrate them into your own custom detectors by simply copying the corresponding files.

### 1. FAAFusion
**File:** `mmrotate/models/necks/faafusion.py`

`FAAFusion` serves as a plug-and-play module for the feature pyramid network. It dynamically aligns the orientation of the high-level feature map to match the low-level feature map before fusion.

```python
model = dict(
    type='OrientedRCNN',
    ......
    neck=dict(
        type='FAAFusionFPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        num_outs=5,
        fusion_modes=['add', 'add', 'faa'],  # P5→P4: add, P4→P3: add, P3→P2: faa
        start_level=0,
        end_level=-1,
        add_extra_convs='on_input',
        fam_cfg=dict(m=7, c_mid=64)),
    ......
}
```
>**Note**: We also provide FAAFusionFPN in the same file, which is a ready-to-use FPN variant integrating FAAFusion.

### 2. FAA Head
**File:** `mmrotate/models/roi_heads/bbox_heads/faa_head.py`

`FAAHead` can directly replace standard RoI heads. It explicitly aligns the 7x7 RoI features to a canonical direction using frequency spectrum analysis, effectively alleviating the task conflict between classification and regression.

```python
model = dict(
    type='OrientedRCNN',
    ......
    roi_head=dict(
        type='OrientedStandardRoIHead',
        ......
        bbox_head=dict(
            type='FAAHead',
            in_channels=256,
            fc_out_channels=1024,
            roi_feat_size=7,
            num_classes=15,
            ......),
        ......),
    ......
}
```


## 📖 Citation

If you find this project helpful for your research, please consider citing our paper:

```
@InProceedings{gcy2026faa,
  title={Fourier Angle Alignment for Oriented Object Detection in Remote Sensing},
  author={Gu, Changyu and Chen, Linwei and Gu, Lin and Fu, Ying},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  month={June},
  year={2026},
  pages={42225-42235}
}

@Article{gcy2026fasa,
  title={Frequency-Aware Spatial Alignment for Oriented Object Detection in Remote Sensing Images},
  author={Gu, Changyu and Fu, Ying and Chen, Linwei and Gu, Lin},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2026},
  doi={10.1109/TGRS.2026.3763780}
}
```

## 💖 Acknowledgement

This project is based on [MMRotate](https://github.com/open-mmlab/mmrotate) and [LSKNet](https://github.com/zcablii/LSKNet). We thank the authors for their wonderful open-source efforts.
