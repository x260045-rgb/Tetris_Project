
import os
import json

from strategy import board_config as cfg

from strategy.board_to_robot import (
    grid_to_robot_xy,
    check_calibration
)


def main():

    # 1. 检查拼图板标定结果
    check_calibration()

    # 2. 测试指定格子的坐标
    row = 5
    col = 3

    x, y = grid_to_robot_xy(row, col)

    print(f"\n第{row}行，第{col}列：")
    print(f"X = {x:.2f} mm")
    print(f"Y = {y:.2f} mm")

    # 3. 保存全部格子的坐标
    grid_points = []

    # ⭐⭐⭐ 遍历所有行和列
    for row in range(cfg.ROWS):

        for col in range(cfg.COLS):

            x, y = grid_to_robot_xy(row, col)

            point = {
                "row": row,
                "col": col,
                "x": x,
                "y": y
            }

            grid_points.append(point)

    # 4. 保存JSON文件
    output_dir = "strategy/outputs"

    os.makedirs(output_dir, exist_ok=True)

    output_path = output_dir + "/board_grid.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            grid_points,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"\n共计算 {len(grid_points)} 个格子")
    print(f"结果保存到：{output_path}")

    print("注意：本程序只计算坐标，不控制机械臂")


if __name__ == "__main__":
    main()
