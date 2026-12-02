
import cv2
import numpy as np


def detect_all_blue(image_path):
    """识别图片中所有独立的蓝色方块。"""

    # 1. 读取照片
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError("图片读取失败：" + image_path)

    height, width = image.shape[:2]

    # 2. 转换为HSV颜色空间
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_blue = (95, 100, 70)
    upper_blue = (130, 255, 255)

    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # 3. 根据之前的标定数据，只保留工作板内部
    with np.load("board_calibration.npz") as data:
        corners = data["pixels"].reshape(4, 2).astype(np.int32)
        image_size = data["image_size"].reshape(-1)

    calib_width = int(image_size[0])
    calib_height = int(image_size[1])

    if (width, height) != (calib_width, calib_height):
        raise ValueError("照片分辨率与标定分辨率不一致")

    board_mask = np.zeros((height, width), dtype=np.uint8)

    cv2.fillPoly(board_mask, [corners], 255)

    mask = cv2.bitwise_and(mask, board_mask)

    # 4. 查找所有蓝色轮廓
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # 5. 创建空列表，用于保存所有方块
    blocks = []

    result_image = image.copy()

    # ⭐⭐⭐ 6. 遍历每一个轮廓
    for contour in contours:

        area = cv2.contourArea(contour)

        # 排除小面积的蓝色干扰
        if area < 1000:
            continue

        # 计算轮廓中心，用于后面排序
        m = cv2.moments(contour)

        if m["m00"] == 0:
            continue

        center_u = int(m["m10"] / m["m00"])
        center_v = int(m["m01"] / m["m00"])

        # 7. 创建当前方块的独立掩膜
        piece_mask = np.zeros_like(mask)

        cv2.drawContours(
            piece_mask,
            [contour],
            -1,
            255,
            -1
        )

        piece_mask = cv2.bitwise_and(piece_mask, mask)

        # 8. 在实体内部寻找候选吸取点
        distance = cv2.distanceTransform(
            piece_mask,
            cv2.DIST_L2,
            5
        )

        _, clearance, _, location = cv2.minMaxLoc(distance)

        u, v = location

        # ⭐⭐⭐ 9. 保存当前方块的信息
        block = {
            "u": int(u),
            "v": int(v),
            "center_u": center_u,
            "center_v": center_v,
            "area_px": float(area),
            "clearance_px": float(clearance)
        }

        blocks.append(block)

        # 画出当前方块的绿色轮廓
        cv2.drawContours(
            result_image,
            [contour],
            -1,
            (0, 255, 0),
            2
        )

    # 10. 按照图片中的位置排列编号
    blocks.sort(
        key=lambda block: (
            block["center_v"],
            block["center_u"]
        )
    )

    # 11. 给各个方块编号并画出抓取点
    for index, block in enumerate(blocks, start=1):

        block["id"] = f"B{index}"

        u = block["u"]
        v = block["v"]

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
            block["id"],
            (u + 10, v - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    return blocks, result_image, mask, width, height
