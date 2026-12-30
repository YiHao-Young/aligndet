# AlignDet — minimal reference implementation

Code accompanying the paper **AlignDet: Adaptive Geometric Alignment for
High-IoU Object Detection** (The Visual Computer).

The package is a patch on top of the official
[MMDetection v3.3.0](https://github.com/open-mmlab/mmdetection/tree/v3.3.0)
release. It contains only the two components proposed in the paper and the
configuration needed to train and evaluate them:

| Path | Type | Role |
| --- | --- | --- |
| `mmdet/models/necks/pafpn_se.py` | new | `PAFPNWithChannelAttention`, the APAN neck (attention after every top-down / bottom-up fusion node) |
| `mmdet/models/layers/se_layer.py` | modified | coordinate attention (CA) and the parallel / serial SE-CA combinations |
| `mmdet/models/layers/__init__.py` | modified | exports the new attention modules |
| `mmdet/models/necks/__init__.py` | modified | registers the APAN neck |
| `mmdet/models/roi_heads/bbox_heads/convfc_bbox_head.py` | modified | `InstanceMoEFCBBoxHead`, the CERHead third cascade stage |
| `mmdet/models/roi_heads/bbox_heads/__init__.py` | modified | exports `InstanceMoEFCBBoxHead` |
| `configs/aligndet/aligndet_r50_dcn_coco.py` | new | main COCO configuration (Cascade R-CNN R50-DCNv2 + APAN + CERHead, 12 epochs) |
| `configs/aligndet/apan_r50_coco_parallel.py` | new | APAN neck comparison with parallel SE-CA fusion (plain R50, no CERHead) |
| `tools/multi_iou_ap.py` | new | AP at every IoU threshold from 0.50 to 0.95 from a single detection file |

Analysis scripts (localization-error decomposition, expert-usage statistics,
per-category plots, DIOR / VOC data preparation), training logs,
configurations of the remaining ablation variants and checkpoints are **not**
included. They are available from the corresponding author on reasonable
request.

## Environment

* Linux, Python 3.8, CUDA 11.8, GCC 9+
* PyTorch 2.1.2, torchvision 0.16.2 (the environment of the reported runs)
* MMEngine 0.10.7, MMCV 2.1.0 **with compiled ops (including DCNv2)**,
  MMDetection v3.3.0

```bash
pip install -r requirements.txt
git clone --depth 1 -b v3.3.0 https://github.com/open-mmlab/mmdetection.git
cd mmdetection
git apply /path/to/aligndet_minimal.patch
pip install -v -e .
```

`mmcv` must be built from source (or installed with `mim install mmcv==2.1.0`)
so that the deformable-convolution CUDA ops are available.

## Data

Standard MS COCO 2017 layout:

```
data/coco/
├── annotations/instances_train2017.json
├── annotations/instances_val2017.json
├── train2017/
└── val2017/
```

## Training

```bash
# single node, 4 GPUs (10 images per GPU, effective batch size 40)
bash tools/dist_train.sh configs/aligndet/aligndet_r50_dcn_coco.py 4

# or a single GPU with a smaller batch size
python tools/train.py configs/aligndet/aligndet_r50_dcn_coco.py
```

The reported runs train in fp16 (`AmpOptimWrapper`). Some MMCV 2.1.0 builds
contain an NMS kernel that only accepts fp32; with such a build training stops
at the first RPN NMS with `expected scalar type Float but found Half` or
`Index put requires the source and destination dtypes match`. In that case
replace `AmpOptimWrapper` by `OptimWrapper` in `optim_wrapper`, remove
`loss_scale`, and train in fp32 — the architecture is unchanged.

## Evaluation

```bash
python tools/test.py configs/aligndet/aligndet_r50_dcn_coco.py \
    work_dirs/aligndet_r50_dcn_coco/best_coco_bbox_mAP_epoch_9.pth
```

To report AP at every IoU threshold, export the detections once and reuse
them:

```bash
python tools/test.py configs/aligndet/aligndet_r50_dcn_coco.py <ckpt> \
    --cfg-options test_evaluator.format_only=True \
                  test_evaluator.outfile_prefix=work_dirs/eval
python tools/multi_iou_ap.py work_dirs/eval.bbox.json
```

## Reported results

`aligndet_r50_dcn_coco.py` corresponds to the main COCO result of the paper
(12 epochs, COCO val2017, single model, single scale):

| AP | AP50 | AP75 | APS | APM | APL |
| --- | --- | --- | --- | --- | --- |
| 43.6 | 63.3 | 48.1 | 24.7 | 47.0 | 59.2 |

Three points that matter for exact reproduction:

1. **Neck variant.** The main run uses `attention_type='SELayer'` in the neck,
   i.e. the SE variant of the APAN block. The parallel SE-CA fusion analysed in
   the APAN ablation is provided as `SE_CA_Parallel` and enabled in
   `apan_r50_coco_parallel.py`; that configuration isolates the neck (plain
   ResNet-50, standard cascade heads) and is not the configuration of the
   reported main result.
2. **Resumed run.** The reported run was interrupted once and resumed from an
   epoch-1 checkpoint of the same recipe. The released configuration trains the
   full 12-epoch schedule in one go, so reproduced numbers can differ by a few
   tenths of an AP point.
3. **Monitoring hooks.** The original runs additionally attached MoE-weight and
   DCN diagnostic hooks. They only log statistics and do not modify the
   forward pass, the loss or the gradients, so they are omitted here.

## Ablation switches

Neck (`model.neck`):

| Argument | Values | Meaning |
| --- | --- | --- |
| `attention_type` | `SELayer` (main run), `ChannelAttention`, `SE_CA_Serial`, `SE_CA_Parallel` | attention module inserted at every fusion node |
| `attention_ratio` | int, default 16 | reduction ratio of the SE branch |
| `ca_ratio` | int, default 16 | reduction ratio of the CA branch |
| `se_ca_fusion_type` | `add`, `mul`, `adaptive` | fusion of the two attention maps in `SE_CA_Parallel` |
| `se_first` | bool, default True | order of the two stages in `SE_CA_Serial` |
| `use_attention_after_topdown` / `use_attention_after_bottomup` | bool | which fusion nodes are recalibrated |

CERHead (`model.roi_head.bbox_head[2]`):

| Argument | Value in the paper |
| --- | --- |
| `num_experts` | 2 |
| `top_k` | 1 |
| `expert_ratio` | 4 (bottleneck 1024 → 256 → 1024) |
| `temperature` | 0.7 |
| `aux_loss_weight` | 0.001 |
| `expert_dropout` | 0.1 |
| `use_moe_residual` | True |

The static-routing control at inference time is obtained by setting
`routing_mode` on the third-stage head after the model is built
(`'dynamic'` by default, `'fixed_expert0'`, `'fixed_expert1'`, `'average'`).

## Licence

Apache License 2.0; see `LICENSE` and `NOTICE`. Modified upstream files keep
their original OpenMMLab copyright headers.

## Citation

```bibtex
@article{yang2026aligndet,
  title   = {AlignDet: Adaptive Geometric Alignment for High-IoU Object Detection},
  author  = {Yang, Yihao and Li, Shuxiao},
  journal = {The Visual Computer},
  year    = {2026}
}
```
