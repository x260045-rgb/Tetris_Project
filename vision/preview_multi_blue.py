
import cv2
import os
import json

# 导入我们自己编写的视觉模块
from vision.multi_blue_detect import detect_all_blue
from vision.coordinate_transform import pixel_to_table_mm
from vision.table_to_robot import table_to_robot_xy


# 图片和结果保存位置
IMAGE_PATH = "vision/images/calibration_photo.jpg"
OUTPUT_DIR = "vision/outputs"


def main():

    # 1. 检测所有蓝色方块
    blocks, result_image, mask, width, height = detect_all_blue(
        IMAGE_PATH
    )

    print(f"\n检测到 {len(blocks)} 个蓝色方块")

    # 创建结果文件夹
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 存储所有方块的机器人坐标
    block_data_list = []

    # ⭐⭐⭐ 2. 逐个转换方块坐标
    for block in blocks:

        u = block["u"]
        v = block["v"]

        # 像素坐标 → 工作板坐标
        x_mm, y_mm = pixel_to_table_mm(
            u, v, width, height
        )

        # 工作板坐标 → 机械臂基坐标
        robot_x, robot_y = table_to_robot_xy(
            x_mm, y_mm
        )

        # 3. 保存当前方块数据
        block_data = {
            "id": block["id"],
            "color": "blue",
            "pick_pixel": [u, v],
            "pick_table_mm": [
                float(x_mm),
                float(y_mm)
            ],
            "pick_robot_xy_mm": [
                float(robot_x),
                float(robot_y)
            ],
            "clearance_px": block["clearance_px"]
        }

        block_data_list.append(block_data)

        # 4. 在终端打印结果
        print(f"\n方块:{block['id']}")
        print(f"像素抓取点：({u}, {v})")
        print(f"台面坐标：({x_mm:.2f}, {y_mm:.2f}) mm")
        print(
            f"机械臂坐标："
            f"({robot_x:.2f}, {robot_y:.2f}) mm"
        )

    # 5. 保存标注图片
    cv2.imwrite(
        f"{OUTPUT_DIR}/multi_blue_result.jpg",
        result_image
    )

    # 6. 保存黑白掩膜
    cv2.imwrite(
        f"{OUTPUT_DIR}/multi_blue_mask.png",
        mask
    )

    # 7. 保存所有方块的数据
    json_path = f"{OUTPUT_DIR}/detected_blocks.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            block_data_list,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n全部方块坐标计算完成")
    print(f"结果保存在：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
