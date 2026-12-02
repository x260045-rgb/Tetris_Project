import math

from strategy.board_to_robot import grid_to_robot_xy
import cv2
import os
import json

from vision.preview_multi_color import PICK_ROI
from vision.multi_color_detect import detect_all_colors

from vision.shape_detect import (
    build_templates,
    build_rectifier,
    rectify_mask,
    normalize_mask,
    classify_shape
)

from vision.pose_detect import (
    estimate_angle,
    table_angle_to_robot,
    calculate_rotation
)

from vision.coordinate_transform import pixel_to_table_mm
from vision.table_to_robot import table_to_robot_xy


IMAGE_PATH = "vision/images/calibration_photo.jpg"

OUTPUT_DIR = "vision/outputs/pose"

TARGET_ANGLE_DEG = 0.0

TARGET_CELLS = [
    (2, 2),
    (2, 3),
    (3, 3),
    (3, 4)
]

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    json_path = OUTPUT_DIR + "/pose_result.json"

    # 避免本次识别失败后继续使用旧坐标
    if os.path.exists(json_path):
        os.remove(json_path)

    # 1. 读取照片
    image = cv2.imread(IMAGE_PATH)

    if image is None:
        raise FileNotFoundError("无法读取照片")

    height, width = image.shape[:2]

    roi = PICK_ROI

    if roi is None:
        roi = cv2.selectROI("Select Pick Area", image)
        cv2.destroyAllWindows()

    # 2. 获取方块及独立掩膜
    blocks, result_image, _ = detect_all_colors(
        image, roi
    )

    if len(blocks) != 1:
        raise ValueError("本次实验只放置一个彩色方块")

    block = blocks[0]

    if block["color"] != "blue":
        raise ValueError("本次实验只使用蓝色Z型方块")

    # 3. 透视矫正
    H = build_rectifier()

    corrected_mask = rectify_mask(
        block["piece_mask"], H
    )

    templates = build_templates()

    # 4. 识别形状
    shape, score, candidate, margin = classify_shape(
        corrected_mask, templates
    )

    if shape != "Z":
        raise ValueError(
            f"未可靠识别为Z型，候选形状：{candidate}"
        )

    # ⭐⭐⭐ 5. 估计方块角度
    angle, angle_score, matched_mask = estimate_angle(
        corrected_mask, shape, templates
    )


    # 7. 计算抓取点机器人坐标
    u = block["u"]
    v = block["v"]

    x_mm, y_mm = pixel_to_table_mm(
        u, v, width, height
    )

    robot_x, robot_y = table_to_robot_xy(
        x_mm, y_mm
    )


    # ===== 1. 计算当前方块的几何中心 =====

    m = cv2.moments(corrected_mask, binaryImage=True)

    if m["m00"] == 0:
        raise ValueError("方块掩膜为空")

    # 上一课透视矫正设置为每毫米2个像素
    center_x_mm = m["m10"] / m["m00"] / 2.0
    center_y_mm = m["m01"] / m["m00"] / 2.0

    center_x, center_y = table_to_robot_xy(
        center_x_mm,
        center_y_mm
    )

    # ===== 2. 计算目标方块的中心 =====

    points = []

    for row, col in TARGET_CELLS:

        x, y = grid_to_robot_xy(row, col)

        points.append((x, y))

    target_x = sum(p[0] for p in points) / 4
    target_y = sum(p[1] for p in points) / 4

    # ===== 3. 计算拼图板目标方向 =====

    x0, y0 = points[0]
    x1, y1 = points[1]

    target_angle = math.degrees(
        math.atan2(y1 - y0, x1 - x0)
    )

    current_angle = table_angle_to_robot(angle)

    delta = calculate_rotation(
        current_angle,
        target_angle
    )

    # ===== 4. 计算偏心抓取向量 =====

    dx = robot_x - center_x
    dy = robot_y - center_y

    # ===== 5. 旋转抓取点偏移向量 =====

    rad = math.radians(delta)

    new_dx = dx * math.cos(rad) - dy * math.sin(rad)

    new_dy = dx * math.sin(rad) + dy * math.cos(rad)

    # ===== 6. 计算最终TCP放置坐标 =====

    place_x = target_x + new_dx
    place_y = target_y + new_dy

    print("方块中心：", center_x, center_y)
    print("目标中心：", target_x, target_y)
    print("抓取点偏移：", dx, dy)
    print("补偿后放置XY:", place_x, place_y)

    # 8. 保存各个中间处理图像
    cv2.imwrite(
        OUTPUT_DIR + "/01_piece_mask.png",
        block["piece_mask"]
    )

    cv2.imwrite(
        OUTPUT_DIR + "/02_corrected_mask.png",
        corrected_mask
    )

    normalized = normalize_mask(corrected_mask)

    cv2.imwrite(
        OUTPUT_DIR + "/03_normalized_mask.png",
        normalized
    )

    cv2.imwrite(
        OUTPUT_DIR + "/04_matched_template.png",
        matched_mask
    )

    # 9. 将实际方块和模板拼接显示
    comparison = cv2.hconcat([
        normalized, matched_mask
    ])

    cv2.imwrite(
        OUTPUT_DIR + "/05_comparison.png",
        comparison
    )

    cv2.putText(
        result_image,
        f"Z {angle:.1f} deg",
        (u + 8, v + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 100, 0),
        2
    )

    cv2.imwrite(
        OUTPUT_DIR + "/06_pose_result.jpg",
        result_image
    )

    # 10. 保存机械臂需要的数据
    result = {
        "shape": shape,
        "shape_score": float(score),
        "shape_margin": float(margin),
        "angle_score": float(angle_score),

        "angle_table_deg": float(angle),
        "target_angle_robot_deg": float(target_angle),
        "delta_robot_deg": float(delta),

        "pick_xy": [
            float(robot_x),
            float(robot_y)
        ],

        "place_xy": [
            float(place_x),
            float(place_y)
        ],

        "target_cells": TARGET_CELLS
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\n========== 姿态识别结果 ==========")
    print(f"形状：{shape}")
    print(f"角度：{angle:.2f} deg")
    print(f"模板匹配得分：{angle_score:.3f}")
    print(f"目标机器人方向：{target_angle:.2f} deg")
    print(f"放置XY:({place_x:.2f}, {place_y:.2f})")
    print(f"机器人需要旋转：{delta:.2f} deg")
    print(f"抓取XY:({robot_x:.2f}, {robot_y:.2f})")
    print(f"结果保存到：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
