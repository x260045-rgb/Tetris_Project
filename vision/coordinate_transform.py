from pathlib import Path
import cv2
import numpy as np


def pixel_to_table_mm(
    u, v, image_width, image_height,
    calibration_file="board_calibration.npz"
):
    """将像素坐标转换为台面局部坐标，单位 mm。"""

    project_dir = Path(__file__).resolve().parent.parent

    calibration_path = project_dir / "board_calibration.npz"

    with np.load(calibration_path) as data:
        src = data["pixels"].astype(np.float32)
        board_w, board_h = data["dimensions"]
        saved_size = data["image_size"]

    # 检查照片分辨率是否与标定时一致
    print("当前传入尺寸:", image_width, image_height)
    print("标定保存尺寸:", saved_size)
    if (image_width, image_height) != tuple(saved_size):
        raise ValueError("图像尺寸发生变化，需要重新标定")

    dst = np.array([
        [0,0],
        [board_w,0],
        [board_w,board_h],
        [0,board_h]
    ],dtype = np.float32)

    H = cv2.getPerspectiveTransform(src,dst)

    point = np.array(
        [[[u,v]]],dtype = np.float32
    )
    result = cv2.perspectiveTransform(point,H)

    x_mm = float(result[0,0,0])
    y_mm = float(result[0,0,1])

    if not (0 <= x_mm <= board_w and 0 <= y_mm <= board_h):
        raise ValueError("目标不在标定的板面范围内")

    return x_mm, y_mm
