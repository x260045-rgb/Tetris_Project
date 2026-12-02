
import cv2
import numpy as np

IMAGE_PATH = "vision/images/calibration_photo.jpg"

# 必须用尺子测量后填写真实尺寸，单位 mm
BOARD_WIDTH_MM = 600.0
BOARD_HEIGHT_MM = 430.0

if BOARD_WIDTH_MM <= 0 or BOARD_HEIGHT_MM <= 0:
    raise ValueError("请先填写实测的板面宽度和高度")

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError("找不到标定照片")

height, width = image.shape[:2]

# 缩小图片，方便在电脑屏幕上点击
scale = min(1.0, 1000 / width, 750 / height)

display = cv2.resize(
    image,
    (round(width * scale), round(height * scale))
)

points = []


def on_mouse(event, x, y, flags, userdata):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:

        # 将显示图上的坐标还原为原图像素坐标
        u = round(x / scale)
        v = round(y / scale)

        points.append([u, v])

        cv2.circle(display, (x, y), 5, (0, 0, 255), -1)

        cv2.putText(
            display, str(len(points)),
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 0, 255), 2
        )

        print(f"角点 {len(points)}:({u}, {v})")


cv2.namedWindow("Calibration")
cv2.setMouseCallback("Calibration", on_mouse)

print("依次点击：左上 → 右上 → 右下 → 左下")
print("按 ESC 可取消")

while len(points) < 4:
    cv2.imshow("Calibration", display)

    if cv2.waitKey(30) & 0xFF == 27:
        cv2.destroyAllWindows()
        raise SystemExit("用户取消标定")

cv2.destroyAllWindows()

# 保存四个角点和真实尺寸
np.savez(
    "board_calibration.npz",
    pixels=np.array(points, dtype=np.float32),
    dimensions=np.array(
        [BOARD_WIDTH_MM, BOARD_HEIGHT_MM],
        dtype=np.float32
    ),
    image_size=np.array([width, height])
)

cv2.imwrite("tetris/vision/images/calibration_preview.jpg", display)

print("四个角点采集成功")
print("标定数据已保存:board_calibration.npz")
