
import cv2
import numpy as np
import os
import json

from collections import Counter

from vision.preview_multi_color import PICK_ROI
from vision.multi_color_detect import COLOR_RANGES

from vision.shape_detect import (
    build_templates,
    build_rectifier,
    rectify_mask,
    classify_shape
)

from vision.pose_detect import (
    estimate_angle,
    table_angle_to_robot
)

from vision.coordinate_transform import pixel_to_table_mm
from vision.table_to_robot import table_to_robot_xy


# ===== 基本参数 =====

IMAGE_PATH = "vision/images/calibration_photo.jpg"

OUTPUT_DIR = "vision/outputs/shapes"

MIN_AREA = 1000

EXPECTED_COUNT = 32

EXPECTED_COLORS = {
    "red": 10,
    "green": 5,
    "blue": 3,
    "purple": 5,
    "yellow": 9
}


def detect_contours(image, valid_mask):
    """分别提取五种颜色的方块轮廓。"""

    hsv = cv2.cvtColor(
        image, cv2.COLOR_BGR2HSV
    )

    kernel = np.ones((3, 3), dtype=np.uint8)

    color_mask = np.zeros_like(valid_mask)

    candidates = []

    for color in EXPECTED_COLORS:

        ranges = COLOR_RANGES[color]

        mask = np.zeros_like(valid_mask)

        # 提取当前颜色
        for lower, upper in ranges:

            lower = list(lower)
            upper = list(upper)

            # 适当放宽绿色和黄色的饱和度下限
            if color in ["green", "yellow"]:
                lower[1] = min(lower[1], 35)

            part_mask = cv2.inRange(
                hsv,
                np.array(lower, dtype=np.uint8),
                np.array(upper, dtype=np.uint8)
            )

            mask = cv2.bitwise_or(
                mask, part_mask
            )

        # 限制识别区域
        mask = cv2.bitwise_and(
            mask, valid_mask
        )

        # 开运算，去除小噪点
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        # 保存当前颜色的掩膜
        cv2.imwrite(
            f"{OUTPUT_DIR}/{color}_mask.png",
            mask
        )

        color_mask = cv2.bitwise_or(
            color_mask, mask
        )

        # 查找当前颜色的独立轮廓
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        count = 0

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < MIN_AREA:
                continue

            candidates.append({
                "color": color,
                "contour": contour,
                "color_mask": mask
            })

            count += 1

        print(f"{color}：检测到 {count} 个候选轮廓")

    # 按图像位置排序
    candidates.sort(
        key=lambda item: (
            cv2.boundingRect(item["contour"])[1],
            cv2.boundingRect(item["contour"])[0]
        )
    )

    cv2.imwrite(
        OUTPUT_DIR + "/color_mask.png",
        color_mask
    )

    cv2.imwrite(
        OUTPUT_DIR + "/foreground_mask.png",
        color_mask
    )

    return candidates


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    json_path = OUTPUT_DIR + "/all_blocks.json"

    # 防止误用旧的识别坐标
    if os.path.exists(json_path):
        os.remove(json_path)

    # ===== 1. 读取当前照片 =====

    image = cv2.imread(IMAGE_PATH)

    if image is None:
        raise FileNotFoundError(
            "无法读取照片：" + IMAGE_PATH
        )

    height, width = image.shape[:2]

    # ===== 2. 设置ROI区域 =====

    roi = PICK_ROI

    if roi is None:

        roi = cv2.selectROI(
            "Pick Area",
            image
        )

        cv2.destroyAllWindows()

    x, y, w, h = map(int, roi)

    if (
        x < 0 or y < 0
        or w <= 0 or h <= 0
        or x + w > width
        or y + h > height
    ):
        raise ValueError("ROI区域无效")

    roi_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    roi_mask[y:y+h, x:x+w] = 255

    # ===== 3. 读取白板标定数据 =====

    with np.load("board_calibration.npz") as data:

        corners = data["pixels"].reshape(4, 2)
        corners = corners.astype(np.int32)

        image_size = data["image_size"].reshape(-1)

    if (width, height) != (
        int(image_size[0]),
        int(image_size[1])
    ):
        raise ValueError("照片与标定分辨率不一致")

    board_mask = np.zeros_like(roi_mask)

    cv2.fillPoly(
        board_mask,
        [corners],
        255
    )

    valid_mask = cv2.bitwise_and(
        board_mask, roi_mask
    )

    # ===== 4. 识别全部彩色方块 =====

    candidates = detect_contours(
        image, valid_mask
    )

    templates = build_templates()

    H = build_rectifier()

    result_image = image.copy()

    blocks = []
    failures = []

    occupied_mask = np.zeros_like(roi_mask)

    print("\n========== 开始形状识别 ==========")

    # ===== 5. 逐个识别形状与角度 =====

    for index, item in enumerate(candidates, 1):

        name = f"P{index}"

        color = item["color"]

        contour = item["contour"]

        bx, by, bw, bh = cv2.boundingRect(contour)

        # 排除ROI边缘的残缺方块
        if (
            bx <= x or by <= y
            or bx + bw >= x + w
            or by + bh >= y + h
        ):
            failures.append(
                f"{name}：ROI边缘截断"
            )
            continue

        # 创建当前方块的独立掩膜
        piece_mask = np.zeros_like(roi_mask)

        cv2.drawContours(
            piece_mask,
            [contour],
            -1,
            255,
            -1
        )

        cv2.imwrite(
            f"{OUTPUT_DIR}/{name}_mask.png",
            piece_mask
        )

        # 检查是否超出有效区域
        outside = cv2.bitwise_and(
            piece_mask,
            cv2.bitwise_not(valid_mask)
        )

        if cv2.countNonZero(outside) > 0:
            failures.append(
                f"{name}：超出有效区域"
            )
            continue

        # 检查不同颜色之间是否重复识别
        overlap = cv2.bitwise_and(
            piece_mask,
            occupied_mask
        )

        total = cv2.countNonZero(piece_mask)

        if total == 0:
            failures.append(f"{name}：空掩膜")
            continue

        overlap_ratio = (
            cv2.countNonZero(overlap) / total
        )

        if overlap_ratio > 0.1:
            failures.append(
                f"{name}：疑似重复识别"
            )
            continue

        occupied_mask = cv2.bitwise_or(
            occupied_mask,
            piece_mask
        )

        # 透视矫正
        corrected = rectify_mask(
            piece_mask, H
        )

        # 每毫米对应2个像素
        area_mm2 = (
            cv2.countNonZero(corrected) / 4.0
        )

        # 识别方块形状
        shape, score, candidate, margin = classify_shape(
            corrected,
            templates
        )

        valid = True

        if not 900 <= area_mm2 <= 1900:

            failures.append(
                f"{name} {color}："
                f"面积异常 {area_mm2:.1f} mm2"
            )

            valid = False

        if shape == "unknown":

            failures.append(
                f"{name} {color}："
                f"形状未知，候选={candidate}，"
                f"得分={score:.3f}，"
                f"领先分数={margin:.3f}"
            )

            valid = False

        # 绘制识别轮廓
        draw_color = (
            (0, 255, 0) if valid
            else (0, 0, 255)
        )

        cv2.drawContours(
            result_image,
            [contour],
            -1,
            draw_color,
            2
        )

        cv2.putText(
            result_image,
            f"{name} {color} {shape}",
            (bx, max(15, by - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            draw_color,
            1
        )

        if not valid:
            continue

        # ===== 6. 识别旋转角度 =====

        angle, angle_score, matched_mask = estimate_angle(
            corrected,
            shape,
            templates
        )

        # ===== 7. 计算方块几何中心 =====

        m = cv2.moments(
            corrected,
            binaryImage=True
        )

        if m["m00"] == 0:
            failures.append(
                f"{name}：无法计算中心"
            )
            continue

        cx_mm = m["m10"] / m["m00"] / 2.0
        cy_mm = m["m01"] / m["m00"] / 2.0

        center_x, center_y = table_to_robot_xy(
            cx_mm,
            cy_mm
        )

        # ===== 8. 计算候选吸取点 =====

        grasp_mask = cv2.bitwise_and(
            piece_mask,
            item["color_mask"]
        )

        distance = cv2.distanceTransform(
            grasp_mask,
            cv2.DIST_L2,
            5
        )

        _, clearance, _, location = cv2.minMaxLoc(
            distance
        )

        if clearance <= 0:
            failures.append(
                f"{name}：没有有效吸取点"
            )
            continue

        u, v = location

        x_mm, y_mm = pixel_to_table_mm(
            u, v,
            width, height
        )

        pick_x, pick_y = table_to_robot_xy(
            x_mm,
            y_mm
        )

        # ===== 9. 保存当前方块信息 =====

        block = {
            "id": name,

            "color": color,

            "shape": shape,

            "shape_score": float(score),

            "angle_score": float(angle_score),

            "angle_table_deg": float(angle),

            "angle_robot_deg": float(
                table_angle_to_robot(angle)
            ),

            "center_xy": [
                float(center_x),
                float(center_y)
            ],

            "pick_xy": [
                float(pick_x),
                float(pick_y)
            ],

            "clearance_px": float(clearance)
        }

        blocks.append(block)

        # 绘制吸取点
        cv2.drawMarker(
            result_image,
            (u, v),
            (0, 0, 255),
            cv2.MARKER_CROSS,
            16,
            2
        )

        print(
            f"{name} {color} {shape} "
            f"角度={angle:.1f} "
            f"得分={score:.3f}"
        )

    # ===== 10. 保存识别结果图 =====

    cv2.imwrite(
        OUTPUT_DIR + "/all_blocks_result.jpg",
        result_image
    )

    # ===== 11. 检查各颜色数量 =====

    actual_colors = Counter(
        block["color"]
        for block in blocks
    )

    print("\n========== 识别数量检查 ==========")

    for color, expected in EXPECTED_COLORS.items():

        actual = actual_colors[color]

        print(
            f"{color}：{actual}/{expected}"
        )

        if actual != expected:

            failures.append(
                f"{color}数量不符："
                f"实际{actual}，需要{expected}"
            )

    print(
        f"\n成功识别数量："
        f"{len(blocks)}/{EXPECTED_COUNT}"
    )

    if len(blocks) != EXPECTED_COUNT:
        failures.append("识别总数量不正确")

    # 保存失败原因，便于查看
    with open(
        OUTPUT_DIR + "/check_report.txt",
        "w",
        encoding="utf-8"
    ) as f:

        if failures:
            f.write("\n".join(failures))
        else:
            f.write("全部识别检查通过")

    if failures:

        print("\n========== 识别问题 ==========")

        for failure in failures:
            print(failure)

        raise RuntimeError(
            "识别检查未通过，请查看check_report.txt"
        )

    # ===== 12. 保存最终识别数据 =====

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            blocks,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n全部32块方块识别完成")


if __name__ == "__main__":
    main()
