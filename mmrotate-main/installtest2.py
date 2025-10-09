from mmdet.apis import init_detector, inference_detector
from mmdet.registry import VISUALIZERS
import mmcv

# 模型配置文件
config_file = './configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py'
# 从下面这个链接中下载权重，新建一个文件夹命名为 checkpoints 存放权重文件
# url: https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth
# 权重文件
checkpoint_file = '//mmrotate-main/checkpoints/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth'

# 测试单张文件
img = './demo/demo.jpg'

# 构建模型
model = init_detector(config_file, checkpoint_file)

image = mmcv.imread(img)
result = inference_detector(model, image)

# 初始化 visualizer
visualizer = VISUALIZERS.build(model.cfg.visualizer)
visualizer.dataset_meta = model.dataset_meta

# 可视化
visualizer.add_datasample(
    'result',
    image,
    data_sample=result,
    draw_gt=False,
    wait_time=0,
    out_file='outputs/result.png'  # optionally, write to output file
)
visualizer.show()