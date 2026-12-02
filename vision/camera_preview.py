import cv2
import pyrealsense2 as rs
from pathlib import Path

# 图片保存位置
save_path = Path(__file__).resolve().parent / "images" / "calibration_photo.jpg"
save_path.parent.mkdir(parents=True, exist_ok=True)

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

try:
    pipeline.start(config)

    print("按 S 拍照并保存")
    print("按 Q 退出")

    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()

        if not color_frame:
            continue

        import numpy as np
        image = np.asanyarray(color_frame.get_data())

        cv2.imshow("RealSense D415", image)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            cv2.imwrite(str(save_path), image)
            print(f"照片已保存：{save_path}")

        elif key == ord("q"):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()