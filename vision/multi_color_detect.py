
import cv2
import numpy as np


# ===== 1. 不同颜色的HSV范围 =====

COLOR_RANGES = {

    "red": [
        ((0, 70, 50), (10, 255, 255)),
        ((170, 70, 50), (179, 255, 255))
    ],

    "yellow": [
        ((15, 120, 80), (33, 255, 255))
    ],

    "green": [
        ((34, 90, 55), (85, 255, 255))
    ],

    "blue": [
        ((95, 70, 70), (130, 255, 255))
    ],

    "purple": [
        ((131, 60, 50), (169, 255, 255))
    ]
}


MIN_AREA = 1000


def detect_all_colors(image, roi):
    """检测指定区域内不同颜色的方块。"""

    height, width = image.shape[:2]

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # ===== 2. 读取已有的工作板标定 =====

    with np.load("board_calibration.npz") as data:

        corners = data["pixels"].reshape(4, 2)
        corners = corners.astype(np.int32)

        image_size = data["image_size"].reshape(-1)

    if (width, height) != (
        int(image_size[0]),
        int(image_size[1])
    ):
        raise ValueError("照片分辨率与标定分辨率不一致")

    # ===== 3. 创建工作板掩膜 =====

    board_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    cv2.fillPoly(
        board_mask,
        [corners],
        255
    )

    # ===== 4. 创建ROI掩膜 =====

    x, y, w, h = roi

    if (
        x < 0 or y < 0
        or w <= 0 or h <= 0
        or x + w > width
        or y + h > height
    ):
        raise ValueError("ROI区域超出照片范围")

    roi_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    # ⭐⭐⭐ 将ROI矩形区域填充为白色
    roi_mask[y:y+h, x:x+w] = 255

    # 同时满足工作板范围和ROI范围
    valid_mask = cv2.bitwise_and(
        board_mask,
        roi_mask
    )

    blocks = []

    color_masks = {}

    result_image = image.copy()

    # ===== 5. 逐种颜色进行分割 =====

    # ⭐⭐⭐ 外层循环：遍历所有颜色
    for color, ranges in COLOR_RANGES.items():

        mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        # 一种颜色可能存在多个HSV区间
        for lower, upper in ranges:

            part_mask = cv2.inRange(
                hsv,
                lower,
                upper
            )

            # 合并同一种颜色的多个掩膜
            mask = cv2.bitwise_or(
                mask,
                part_mask
            )

        # 排除工作板外和ROI外的区域
        mask = cv2.bitwise_and(
            mask,
            valid_mask
        )

        color_masks[color] = mask

        # ===== 6. 查找当前颜色的所有轮廓 =====

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # ⭐⭐⭐ 内层循环：遍历当前颜色的所有轮廓
        for contour in contours:

            area = cv2.contourArea(contour)

            if area < MIN_AREA:
                continue

            # 排除被ROI边界截断的候选目标
            bx, by, bw, bh = cv2.boundingRect(contour)

            if (
                bx <= x or by <= y
                or bx + bw >= x + w
                or by + bh >= y + h
            ):
                print(f"跳过ROI边缘的{color}目标")
                continue

            # ===== 7. 计算轮廓中心 =====

            m = cv2.moments(contour)

            if m["m00"] == 0:
                continue

            center_u = int(m["m10"] / m["m00"])
            center_v = int(m["m01"] / m["m00"])

            # ===== 8. 计算候选吸取点 =====

            piece_mask = np.zeros_like(mask)

            cv2.drawContours(
                piece_mask,
                [contour],
                -1,
                255,
                -1
            )

            piece_mask = cv2.bitwise_and(
                piece_mask,
                mask
            )

            distance = cv2.distanceTransform(
                piece_mask,
                cv2.DIST_L2,
                5
            )

            _, clearance, _, location = cv2.minMaxLoc(
                distance
            )

            u, v = location

            # ===== 9. 保存当前方块信息 =====

            block = {
                "color": color,
                "u": int(u),
                "v": int(v),
                "center_u": center_u,
                "center_v": center_v,
                "area_px": float(area),
                "clearance_px": float(clearance),
                "piece_mask": piece_mask 
            }

            blocks.append(block)

            cv2.drawContours(
                result_image,
                [contour],
                -1,
                (0, 255, 0),
                2
            )

    # ===== 10. 按图像位置排序 =====

    blocks.sort(
        key=lambda block: (
            block["center_v"],
            block["center_u"]
        )
    )

    # ===== 11. 绘制编号、颜色和抓取点 =====

    for index, block in enumerate(blocks, start=1):

        block["id"] = f"P{index}"

        u = block["u"]
        v = block["v"]

        label = f"{block['id']} {block['color']}"

        cv2.drawMarker(
            result_image,
            (u, v),
            (0, 0, 255),
            cv2.MARKER_CROSS,
            20,
            2
        )

        cv2.putText(
            result_image,
            label,
            (u + 8, v - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2
        )

    # 绘制ROI区域边框
    cv2.rectangle(
        result_image,
        (x, y),
        (x+w-1, y+h-1),
        (255, 0, 0),
        2
    )

    return blocks, result_image, color_masks
