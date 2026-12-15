"""

Step 1: Image Enhancement Step
Contract: enhance_fn(image: np.ndarray) -> np.ndarray:

The first step of the pipeline will be to use the cv2 library from python to enchance the base image if need be. The documentation to the library can be found here: https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html.


Step 2: Channel Selection Step
Contract: channel_fn(image: np.ndarray) -> np.ndarray:

The next step is choose to extract a specific color channel from the image array. One color or a combination of colors or the original image may be chosen. As before the cv2 library is used.

"""
import cv2
import numpy as np

""" Step 1 """

# Baseline: no enhancement applied
def enhance_none(image: np.ndarray) -> np.ndarray:
    return image

""" Contrast """

# Ashley
def enhance_contrast_increase_25(image: np.ndarray) -> np.ndarray:
    contrast = 1.25
    brightness = 0
    return cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)

# Ashley
def enhance_contrast_increase_50(image: np.ndarray) -> np.ndarray:
    contrast = 1.5
    brightness = 0
    return cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)

# Ashley
def enhance_contrast_increase_75(image: np.ndarray) -> np.ndarray:
    contrast = 1.75
    brightness = 0
    return cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)

""" Brightness """

# Ashley
def enhance_brightness_decrease_50(image: np.ndarray) -> np.ndarray:
    contrast = 1.0
    brightness = -50
    return cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)

# Ashley
def enhance_brightness_increase_50(image: np.ndarray) -> np.ndarray:
    contrast = 1.0
    brightness = 50
    return cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)

# Ashley
def enhance_brightness_increase_100(image: np.ndarray) -> np.ndarray:
    contrast = 1.0
    brightness = 100
    return cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)

""" Laplacian """

# Ashley
def enhance_laplacian_simple(image: np.ndarray) -> np.ndarray:
    return cv2.Laplacian(image, -1)

# Ashley
def enhance_laplacian_precise(image: np.ndarray) -> np.ndarray:
    laplacian_64f = cv2.Laplacian(image, cv2.CV_64F)
    laplacian_uint8 = cv2.convertScaleAbs(laplacian_64f)
    return laplacian_uint8

""" Saturation """

# Alex
def enhance_saturation_increase_50(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    s = cv2.convertScaleAbs(s, alpha=1.5, beta=0)
    return cv2.cvtColor(cv2.merge((h, s, v)), cv2.COLOR_HSV2RGB)

""" Sharpen """

# Alex
def enhance_sharpen(image: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    return cv2.addWeighted(image, 1.5, blurred, -0.5, 0)

""" Deskew """

# Alex
def deskew_rotation(image: np.ndarray):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    card = cv2.inRange(hsv, (0, 0, 150), (180, 60, 255))
    contours, _ = cv2.findContours(card, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    _, _, angle = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    if angle > 45:
        angle -= 90
    height, width = image.shape[:2]
    return cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)


def enhance_deskew(image: np.ndarray) -> np.ndarray:
    rotation = deskew_rotation(image)
    if rotation is None:
        return image
    height, width = image.shape[:2]
    return cv2.warpAffine(image, rotation, (width, height), borderMode=cv2.BORDER_REPLICATE)


# Alex
CARD_WIDTH = 900
CARD_HEIGHT = int(round(CARD_WIDTH * 54.0 / 85.6))


def card_corners(image: np.ndarray):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    card = cv2.inRange(hsv, (0, 0, 150), (180, 60, 255))
    card = cv2.morphologyEx(card, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(card, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)
    if cv2.contourArea(outline) < 0.1 * image.shape[0] * image.shape[1]:
        return None
    hull = cv2.convexHull(outline)
    for eps in (0.01, 0.02, 0.03, 0.05):
        poly = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(poly) == 4:
            pts = poly.reshape(4, 2).astype(np.float32)
            s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
            return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)
    return None


def flatten_transform(image: np.ndarray, width: int = CARD_WIDTH):
    corners = card_corners(image)
    if corners is None:
        return deskew_rotation(image)
    height = int(round(width * 54.0 / 85.6))
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    return cv2.getPerspectiveTransform(corners, target)


def apply_transform(image: np.ndarray, transform, width: int = CARD_WIDTH) -> np.ndarray:
    if transform is None:
        return image
    if transform.shape == (3, 3):
        return cv2.warpPerspective(image, transform, (width, int(round(width * 54.0 / 85.6))), borderMode=cv2.BORDER_REPLICATE)
    height, width = image.shape[:2]
    return cv2.warpAffine(image, transform, (width, height), borderMode=cv2.BORDER_REPLICATE)


def enhance_flatten(image: np.ndarray) -> np.ndarray:
    return apply_transform(image, flatten_transform(image))


# Alex
DENOISE_WIDTH = 600


def denoise(gray: np.ndarray) -> np.ndarray:
    low, high = np.percentile(gray, 1), np.percentile(gray, 99)
    stretched = np.clip((gray.astype(np.float32) - low) * 255 / max(high - low, 1), 0, 255).astype(np.uint8)
    return cv2.medianBlur(stretched, 3)


def unrotate_boxes(result: list[dict], rotation: np.ndarray) -> list[dict]:
    matrix = rotation if rotation.shape == (3, 3) else np.vstack([rotation, [0, 0, 1]])
    inverse = np.linalg.inv(matrix)
    restored = []
    for r in result:
        x1, y1, x2, y2 = r["box"]
        corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], dtype=float) @ inverse.T
        corners = corners[:, :2] / corners[:, 2:3]
        box = [corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max()]
        restored.append({**r, "box": [round(float(v), 1) for v in box]})
    return restored

""" Step 2 """

# Baseline: no channel applied
def channel_none(image: np.ndarray) -> np.ndarray:
    return image

""" Single Colors """

# Ashley
def channel_blue(image: np.ndarray) -> np.ndarray:
    r, g, b = cv2.split(image)
    return b

# Ashley
def channel_green(image: np.ndarray) -> np.ndarray:
    r, g, b = cv2.split(image)
    return g

# Ashley
def channel_red(image: np.ndarray) -> np.ndarray:
    r, g, b = cv2.split(image)
    return r

""" Multicolors """

# Alex
def channel_red_green(image: np.ndarray) -> np.ndarray:
    return cv2.addWeighted(image[:, :, 0], 0.5, image[:, :, 1], 0.5, 0)

# Alex
def channel_green_blue(image: np.ndarray) -> np.ndarray:
    return cv2.addWeighted(image[:, :, 1], 0.5, image[:, :, 2], 0.5, 0)

# Alex
def channel_red_blue(image: np.ndarray) -> np.ndarray:
    return cv2.addWeighted(image[:, :, 0], 0.5, image[:, :, 2], 0.5, 0)

""" Grayscale """

# Alex
def channel_grayscale(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

""" Options """

enhancement_options = {
    "none": enhance_none,
    
    "+.25 contrast": enhance_contrast_increase_25,
    "+.50 contrast": enhance_contrast_increase_50,
    "+.75 contrast": enhance_contrast_increase_75,
    
    "-50 brightness": enhance_brightness_decrease_50,
    "+50 brightness": enhance_brightness_increase_50,
    "+100 brightness": enhance_brightness_increase_100,
    
    "simple laplacian": enhance_laplacian_simple,
    "precise laplacian": enhance_laplacian_precise,
    
    "+50% saturation": enhance_saturation_increase_50,
    "sharpen": enhance_sharpen,
    "deskew": enhance_deskew,
    "flatten": enhance_flatten,
}

channel_options = {
    "none": channel_none,

    "blue": channel_blue,
    "green": channel_green,
    "red": channel_red,
    
    "red-green": channel_red_green,
    "green-blue": channel_green_blue,
    "red-blue": channel_red_blue,

    "grayscale": channel_grayscale,
}

"""Returns the processed image and the deskew rotation or flattening transform if any"""
def preprocess(image, enhancement, channel):
      if enhancement == "flatten":
            transform = flatten_transform(image)
            return channel_options[channel](apply_transform(image, transform)), transform
      if enhancement == "flatten-denoise":
            transform = flatten_transform(image, DENOISE_WIDTH)
            return denoise(channel_options[channel](apply_transform(image, transform, DENOISE_WIDTH))), transform
      rotation = deskew_rotation(image) if enhancement == "deskew" else None
      x = enhancement_options[enhancement](image)
      return channel_options[channel](x), rotation