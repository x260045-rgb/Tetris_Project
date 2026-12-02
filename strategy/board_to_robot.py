
import math

from strategy import board_config as cfg


def check_points():
    """检查四个标定点是否填写。"""

    for point in [cfg.A, cfg.B, cfg.C, cfg.D]:

        if point is None:
            raise ValueError("请先填写A、B、C、D实际坐标")

        if len(point) != 2:
            raise ValueError("标定点必须包含X和Y")

        if not all(math.isfinite(v) for v in point):
            raise ValueError("标定点存在无效数值")


def grid_to_robot_xy(row, col):
    """将拼图板行列坐标转换为机械臂基坐标。"""

    check_points()

    # 1. 检查格子是否超出拼图板范围
    if not (0 <= row < cfg.ROWS):
        raise ValueError("行号超出拼图板范围")

    if not (0 <= col < cfg.COLS):
        raise ValueError("列号超出拼图板范围")

    # 2. 获取三个参考点
    ax, ay = cfg.A
    bx, by = cfg.B
    cx, cy = cfg.C

    # ⭐⭐⭐ 3. 计算每移动一列的XY变化量
    col_dx = (bx - ax) / (cfg.COLS - 1)
    col_dy = (by - ay) / (cfg.COLS - 1)

    # ⭐⭐⭐ 4. 计算每移动一行的XY变化量
    row_dx = (cx - ax) / (cfg.ROWS - 1)
    row_dy = (cy - ay) / (cfg.ROWS - 1)

    # ⭐⭐⭐ 5. 计算最终机械臂坐标
    x = ax + col * col_dx + row * row_dx

    y = ay + col * col_dy + row * row_dy

    return x, y


def check_calibration():
    """输出标定精度检查结果。"""

    check_points()

    ax, ay = cfg.A
    bx, by = cfg.B
    cx, cy = cfg.C

    # 计算两个方向的实际长度
    ab = math.hypot(bx - ax, by - ay)
    ac = math.hypot(cx - ax, cy - ay)

    # 检查三个参考点是否近似共线
    cross = (bx - ax) * (cy - ay) \
          - (by - ay) * (cx - ax)

    if ab == 0 or ac == 0:
        raise ValueError("标定点重复")

    if abs(cross) / (ab * ac) < 0.1:
        raise ValueError("三个标定点接近共线")

    col_pitch = ab / (cfg.COLS - 1)
    row_pitch = ac / (cfg.ROWS - 1)

    # 根据A、B、C预测D点坐标
    predicted_x, predicted_y = grid_to_robot_xy(
        cfg.ROWS - 1,
        cfg.COLS - 1
    )

    actual_x, actual_y = cfg.D

    # 计算预测D点与实际D点的距离
    error = math.hypot(
        predicted_x - actual_x,
        predicted_y - actual_y
    )

    print("========== 拼图板标定检查 ==========")

    print(f"实测AB距离:{ab:.3f} mm")
    print(f"实测AC距离:{ac:.3f} mm")

    print(f"计算列节距：{col_pitch:.3f} mm")
    print(f"参考列节距：{cfg.COL_PITCH:.3f} mm")

    print(f"计算行节距：{row_pitch:.3f} mm")
    print(f"参考行节距：{cfg.ROW_PITCH:.3f} mm")

    print(f"D点预测坐标:({predicted_x:.2f}, {predicted_y:.2f})")
    print(f"D点实际坐标:({actual_x:.2f}, {actual_y:.2f})")

    print(f"D点预测误差:{error:.3f} mm")

    return error
