import cv2
from pathlib import Path
from vision.vision_detect import detect_blue

# 当前项目目录
BASE_DIR = Path(__file__).resolve().parent

# 使用最新拍摄的照片
image_path = BASE_DIR / "vision/images/calibration_photo.jpg"

# 调用你已经写好的蓝色方块识别函数
u, v, width, height = detect_blue(str(image_path))

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(f"无法读取图片：{image_path}")

# 在识别中心绘制红点
cv2.circle(image, (int(u), int(v)), 7, (0, 0, 255), -1)

# 保存检测结果
output = BASE_DIR / "vision/images/debug_target.jpg"
cv2.imwrite(str(output), image)

print(f"识别中心：({u}, {v})")
print(f"图片尺寸：{width} × {height}")
print(f"结果已保存：{output}")