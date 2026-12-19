_base_ = './oriented_rcnn_r50_fpn_1x_dota_le90_faa.py'

custom_imports = dict(
    imports=['mmrotate.models.necks.faa_cvpr_cuda_v8'],
    allow_failed_imports=False)

model = dict(
    neck=dict(type='FAAFusionFPNCVPRV8'),
    roi_head=dict(bbox_head=dict(type='FAAHeadCVPRV8')))
