import math

import cv2
import numpy as np
from numpy.typing import NDArray


def read_mono16_image_from_bytes(data: bytes) -> NDArray[np.uint16]:
    """
    Read a custom mono16 thermal image from raw bytes and return as a 2D numpy array.
    """
    image_data = np.frombuffer(data, dtype=np.uint16)
    total_pixels = image_data.size
    width = int(math.sqrt(total_pixels))
    height = total_pixels // width
    while width * height != total_pixels:
        width += 1
        height = total_pixels // width
    return image_data[: width * height].reshape((height, width))


def convert_mono16_bytes_to_png_bytes(data: bytes) -> bytes:
    """
    Convert raw mono16 bytes to a normalized PNG image in memory.
    Returns the PNG image bytes.
    """
    image_16bit = read_mono16_image_from_bytes(data)

    dst: NDArray[np.uint8] = np.zeros_like(image_16bit, dtype=np.uint8)

    cv2.normalize(
        image_16bit,
        dst=dst,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
        dtype=cv2.CV_8U,
    )

    image_8bit = dst

    success, png_bytes = cv2.imencode(".png", image_8bit)
    if not success:
        raise ValueError("Failed to encode PNG")
    return png_bytes.tobytes()
