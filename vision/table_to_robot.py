
import cv2
import numpy as np

from .calibration_points import POINTS

# 初步标定的独立检查阈值，单位 mm
# 仅用于停止明显错误的数据，不代表已满足抓取精度
MAX_CHECK_ERROR_MM = 3.5


def build_transform():
    """利用 A、B、C 标定，利用 D 检查误差。"""

    # 1. 检查四组实测数据
    for name in ["A", "B", "C", "D"]:
        point = POINTS[name]

        if point["table"] is None or point["robot"] is None:
            raise ValueError(
                f"参考点 {name} 尚未填写真实测量数据"
            )

    # 2. 三个工作台参考点
    src = np.array([
        POINTS[name]["table"]
        for name in ["A", "B", "C"]
    ], dtype=np.float32)

    # 3. 三个对应的机器人基坐标
    dst = np.array([
        POINTS[name]["robot"]
        for name in ["A", "B", "C"]
    ], dtype=np.float32)

    # 三个标定点不能共线
    ab = src[1] - src[0]
    ac = src[2] - src[0]
    area2 = abs(ab[0] * ac[1] - ab[1] * ac[0])

    if area2 < 1.0:
        raise ValueError("A、B、C 太接近共线，请重新选点")

    # ⭐⭐⭐ 4. 计算二维仿射变换矩阵
    M = cv2.getAffineTransform(src, dst)

    # 5. 用没有参与计算的 D 点检查
    check_table = np.array(
        [[POINTS["D"]["table"]]],
        dtype=np.float32
    )

    predicted = cv2.transform(check_table, M)[0, 0]

    measured = np.array(
        POINTS["D"]["robot"], dtype=np.float64
    )

    error = np.linalg.norm(predicted - measured)

    print(f"D 点独立检查误差：{error:.2f} mm")

    if error > MAX_CHECK_ERROR_MM:
        raise ValueError(
            "坐标变换误差较大，停止使用这组标定数据"
        )

    return M


def table_to_robot_xy(x_mm, y_mm):
    """台面 XY(mm)转换为机器人基坐标 XY(mm)。"""

    M = build_transform()

    # ⭐⭐⭐ 待转换的台面坐标
    point = np.array(
        [[[x_mm, y_mm]]],
        dtype=np.float32
    )

    # ⭐⭐⭐ 执行坐标变换
    result = cv2.transform(point, M)

    robot_x = float(result[0, 0, 0])
    robot_y = float(result[0, 0, 1])

    return robot_x, robot_y
