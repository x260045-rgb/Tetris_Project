
import cv2
import os
import json

from vision.multi_color_detect import detect_all_colors
from vision.coordinate_transform import pixel_to_table_mm
from vision.table_to_robot import table_to_robot_xy


IMAGE_PATH = "vision/images/calibration_photo.jpg"

OUTPUT_DIR = "vision/outputs/multi_color"

# 第一次运行时手动框选ROI
# 后续填写框选得到的 (x, y, w, h)
PICK_ROI = None


def main():

    # 1. 读取照片
    image = cv2.imread(IMAGE_PATH)

    if image is None:
        raise FileNotFoundError("无法读取照片：" + IMAGE_PATH)

    height, width = image.shape[:2]

    # 2. 设置待抓取区域
    if PICK_ROI is None:

        roi = cv2.selectROI(
            "Select Pick Area",
            image,
            showCrosshair=True,
            fromCenter=False
        )

        cv2.destroyAllWindows()

    else:
        roi = PICK_ROI

    x, y, w, h = roi

    if w <= 0 or h <= 0:
        raise ValueError("没有选择有效的ROI区域")

    print("当前ROI:", roi)
    print(f"下次可以设置 PICK_ROI = {roi}")

    # ⭐⭐⭐ 3. 检测所有不同颜色的方块
    blocks, result_image, color_masks = detect_all_colors(
        image,
        roi
    )

    print(f"\n共检测到 {len(blocks)} 个方块")

    block_data_list = []

    # ⭐⭐⭐ 4. 逐个计算方块的机器人坐标
    for block in blocks:

        u = block["u"]
        v = block["v"]

        # 像素坐标转台面坐标
        x_mm, y_mm = pixel_to_table_mm(
            u, v, width, height
        )

        # 台面坐标转机械臂坐标
        robot_x, robot_y = table_to_robot_xy(
            x_mm, y_mm
        )

        block_data = {
            "id": block["id"],
            "color": block["color"],
            "pick_pixel": [u, v],
            "pick_table_mm": [
                float(x_mm),
                float(y_mm)
            ],
            "pick_robot_xy_mm": [
                float(robot_x),
                float(robot_y)
            ],
            "area_px": block["area_px"],
            "clearance_px": block["clearance_px"]
        }

        block_data_list.append(block_data)

        print(f"\n{block['id']}:{block['color']}")

        print(f"像素坐标：({u}, {v})")

        print(
            f"机械臂坐标："
            f"({robot_x:.2f}, {robot_y:.2f}) mm"
        )

    # 5. 创建输出文件夹
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 6. 保存最终识别结果图片
    cv2.imwrite(
        OUTPUT_DIR + "/multi_color_result.jpg",
        result_image
    )

    # 7. 分别保存各种颜色的掩膜
    for color, mask in color_masks.items():

        cv2.imwrite(
            f"{OUTPUT_DIR}/{color}_mask.png",
            mask
        )

    # 8. 保存所有方块信息
    json_path = OUTPUT_DIR + "/detected_blocks_color.json"

    with open(json_path, "w", encoding="utf-8") as f:

        json.dump(
            block_data_list,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n全部颜色识别完成")
    print(f"结果保存在：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
