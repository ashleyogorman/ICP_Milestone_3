import cv2
import io
import numpy as np
from PIL import Image

LEVELS = ["L0", "L1", "L2", "L3", "L4"]

def decode(b):
    return np.array(Image.open(io.BytesIO(b)))

def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()

def apply_drift(image, sigma, brightness, quality):
    image = cv2.GaussianBlur(image, (0, 0), sigma)
    image = cv2.convertScaleAbs(image, alpha=1, beta=brightness)
    _, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(jpeg, cv2.IMREAD_UNCHANGED)

def degrade_l0(image):
    return image

def degrade_l1(image):
    return apply_drift(image, 0.5, -10, 70)

def degrade_l2(image):
    return apply_drift(image, 1.0, -20, 50)

def degrade_l3(image):
    return apply_drift(image, 1.5, -40, 30)

def degrade_l4(image):
    return apply_drift(image, 2.0, -60, 15)


def degrade(png, level):
    image = decode(png)
    if level == "L0":
        image = degrade_l0(image)
    elif level == "L1":
        image = degrade_l1(image)
    elif level == "L2":
        image = degrade_l2(image)
    elif level == "L3":
        image = degrade_l3(image)
    elif level == "L4":
        image = degrade_l4(image)
    else:
        raise ValueError(f"unknown level {level}, choose from {LEVELS}")
    return png_bytes(image)