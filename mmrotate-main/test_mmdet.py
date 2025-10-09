import mmcv
from mmdet.apis import init_detector, inference_detector
from mmdet.utils import register_all_modules
from mmdet.registry import VISUALIZERS
config_file = 'yolof_r50_c5_8x8_1x_coco.py'
checkpoint_file = 'yolof_r50_c5_8x8_1x_coco_20210425_024427-8e864411.pth'
register_all_modules()
model = init_detector(config_file, checkpoint_file, device='cpu') # or device='cuda:0'
img=mmcv.imread('demo.jpg')
result=inference_detector(model, img)
visualizer=VISUALIZERS.build(model.cfg.visualizer)
visualizer.dataset_meta = model.dataset_meta
visualizer.add_datasample(
    'result',
    img,
    data_sample=result,
    draw_gt=False,
    wait_time=0,
)
visualizer.show()