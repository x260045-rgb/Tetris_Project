
import cv2
import numpy as np


# ===== 1. 七种标准形状 =====

SHAPES = {

    "I": [
        [1, 1, 1, 1]
    ],

    "O": [
        [1, 1],
        [1, 1]
    ],

    "T": [
        [1, 1, 1],
        [0, 1, 0]
    ],

    "S": [
        [0, 1, 1],
        [1, 1, 0]
    ],

    "Z": [
        [1, 1, 0],
        [0, 1, 1]
    ],

    "L": [
        [1, 0],
        [1, 0],
        [1, 1]
    ],

    "J": [
        [0, 1],
        [0, 1],
        [1, 1]
    ]
}


CANVAS_SIZE = 112       # 统一的模板画布尺寸
SHAPE_SIZE = 64         # 方块最长边的归一化尺寸
ANGLE_STEP = 5          # 每次旋转5度

MIN_SCORE = 0.77
MIN_MARGIN = 0.05       # 第一名至少领先第二名的分数


# ===== 2. 建立透视变换矩阵 =====

def build_rectifier():

    with np.load("board_calibration.npz") as data:

        src = data["pixels"].reshape(4, 2)
        src = src.astype(np.float32)

    # 原白色工作板尺寸600×430mm
    # 设置为每毫米对应2个像素
    dst = np.float32([
        [0, 0],
        [1200, 0],
        [1200, 860],
        [0, 860]
    ])

    H = cv2.getPerspectiveTransform(src, dst)

    return H


def rectify_mask(mask, H):
    """将方块掩膜转换到近似俯视平面。"""

    corrected = cv2.warpPerspective(
        mask,
        H,
        (1201, 861),
        flags=cv2.INTER_NEAREST
    )

    return corrected


# ===== 3. 图像尺寸归一化 =====

def normalize_mask(mask):

    # 获取方块的外接矩形
    x, y, w, h = cv2.boundingRect(mask)

    if w == 0 or h == 0:
        raise ValueError("方块掩膜为空")

    # 裁剪出包含方块的最小区域
    cropped = mask[y:y+h, x:x+w]

    # 保持原来的宽高比例
    scale = SHAPE_SIZE / max(w, h)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_NEAREST
    )

    # 创建统一大小的黑色画布
    canvas = np.zeros(
        (CANVAS_SIZE, CANVAS_SIZE),
        dtype=np.uint8
    )

    # 计算居中放置的位置
    left = (CANVAS_SIZE - new_w) // 2
    top = (CANVAS_SIZE - new_h) // 2

    canvas[
        top:top+new_h,
        left:left+new_w
    ] = resized

    return canvas


# ===== 4. 创建标准模板 =====

def create_template(grid):

    # 将0和1转换成0和255
    mask = np.array(grid, dtype=np.uint8) * 255

    rows, cols = mask.shape

    # 将每一个小格放大为20×20像素
    mask = cv2.resize(
        mask,
        (cols * 20, rows * 20),
        interpolation=cv2.INTER_NEAREST
    )

    return normalize_mask(mask)


# ===== 5. 图像旋转 =====

def rotate_mask(mask, angle):

    center = (
        (CANVAS_SIZE - 1) / 2,
        (CANVAS_SIZE - 1) / 2
    )

    M = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    rotated = cv2.warpAffine(
        mask,
        M,
        (CANVAS_SIZE, CANVAS_SIZE),
        flags=cv2.INTER_NEAREST
    )

    return rotated


def build_templates():

    templates = {}

    for shape_name, grid in SHAPES.items():

        base_mask = create_template(grid)

        shape_templates = []

        # 每5度生成一个模板
        for angle in range(0, 360, ANGLE_STEP):

            rotated = rotate_mask(
                base_mask, angle
            )

            normalized = normalize_mask(rotated)

            shape_templates.append(normalized)

        templates[shape_name] = shape_templates

    return templates


# ===== 6. 计算IoU相似度 =====

def calculate_iou(mask1, mask2):

    intersection = cv2.bitwise_and(
        mask1, mask2
    )

    union = cv2.bitwise_or(
        mask1, mask2
    )

    intersection_area = cv2.countNonZero(
        intersection
    )

    union_area = cv2.countNonZero(union)

    if union_area == 0:
        return 0.0

    return intersection_area / union_area


# ===== 7. 判断方块属于哪种形状 =====

def classify_shape(piece_mask, templates):

    if cv2.countNonZero(piece_mask) == 0:
        return "unknown", 0.0, "unknown", 0.0

    normalized = normalize_mask(piece_mask)

    scores = {}

    # ⭐⭐⭐ 遍历七种形状
    for shape_name, shape_templates in templates.items():

        best_score = 0.0

        # 遍历当前形状的所有旋转模板
        for template in shape_templates:

            score = calculate_iou(
                normalized,
                template
            )

            if score > best_score:
                best_score = score

        scores[shape_name] = best_score

    # 按照匹配得分从高到低排列
    ranking = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    best_shape, best_score = ranking[0]

    second_shape, second_score = ranking[1]

    margin = best_score - second_score

    # 相似度不足或两种形状过于接近
    if best_score < MIN_SCORE or margin < MIN_MARGIN:
        return "unknown", best_score, best_shape, margin

    return best_shape, best_score, best_shape, margin
