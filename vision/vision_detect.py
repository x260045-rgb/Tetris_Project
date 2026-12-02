import cv2

image_path = "vision/images/calibration_preview.jpg"

def detect_blue(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError("图片读取失败")

    height , width = image.shape[:2]

    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)

    blue_mask = cv2.inRange(
        hsv,
        (95,100,70),
        (130,255,255)
    )
    contours , _ = cv2.findContours(
        blue_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = [
        c for c in contours
        if cv2.contourArea(c)>1000
    ]
    # candidates = []
    # for c in contours:
        # if c > 1000:
        # candidate.append(c)
    if not candidates:
        raise FileNotFoundError("没有找到蓝色目标")

    target = max(candidates,key = cv2.contourArea)

    m = cv2.moments(target)
    if m["m00"] == 0:
        raise RuntimeError("无法计算目标中心")

    u = round(m["m10"] / m["m00"])
    v = round(m["m01"] / m["m00"])

    result = image.copy()
    cv2.drawContours(result,[target],-1,(0,255,0),3)
    cv2.circle(result,(u,v),8,(0,0,255),-1)

    cv2.imwrite("tetris/vision/images/blue_detect.jpg",result)

    return u , v , width , height

if __name__ == "__main__":
    u , v , height ,width = detect_blue(image_path)
    print(f"图像尺寸：{width} * {height}")
    print(f"方块中心：({u}, {v})")