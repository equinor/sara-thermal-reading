import io
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import tifffile
from numpy.typing import NDArray

from sara_thermal_reading.thermal_conversion.thermal_convert import (
    convert_fff_to_tiff_bytes,
    convert_numpy_to_jpg,
    create_thermal_jpeg,
    create_thermal_plot,
)

TEST_DATA_DIR = Path(__file__).parent / "test_data"
FFF_PATH = TEST_DATA_DIR / "test_fff_formatted_image.fff"
TIFF_PATH = TEST_DATA_DIR / "test_thermal_image.tiff"
JPEG_PATH = TEST_DATA_DIR / "test_thermal_image.jpg"

TIFF_FILE_SIGNATURE_BIG_ENDIAN = b"MM\x00\x2a"
TIFF_FILE_SIGNATURE_LITTLE_ENDIAN = b"II\x2a\x00"
TIFF_FILE_SIGNATURE_LENGTH = 4
JPEG_FILE_SIGNATURE = b"\xff\xd8"
JPEG_FILE_SIGNATURE_LENGTH = 2

SINGLE_CHANNEL_IMAGE_DIMENSIONS = 2
RGB_IMAGE_DIMENSIONS = 3
RGB_CHANNEL_COUNT = 3


def test_convert_fff_to_tiff_bytes() -> None:
    fff: bytes = FFF_PATH.read_bytes()
    tiff: bytes = convert_fff_to_tiff_bytes(fff)
    image = tifffile.imread(io.BytesIO(tiff))

    assert tiff[:TIFF_FILE_SIGNATURE_LENGTH] in (
        TIFF_FILE_SIGNATURE_BIG_ENDIAN,
        TIFF_FILE_SIGNATURE_LITTLE_ENDIAN,
    )
    assert image.dtype == np.float32
    assert image.ndim == SINGLE_CHANNEL_IMAGE_DIMENSIONS


def test_create_thermal_jpeg() -> None:
    tiff: bytes = TIFF_PATH.read_bytes()
    jpeg: bytes = create_thermal_jpeg(tiff)

    assert jpeg[:JPEG_FILE_SIGNATURE_LENGTH] == JPEG_FILE_SIGNATURE
    assert len(jpeg) > 0


def test_convert_numpy_to_jpg() -> None:
    # Decode the reference JPEG to a numpy array and re-encode it
    image = cv2.imread(str(JPEG_PATH))
    assert image is not None
    image_rgb: NDArray[np.uint8] = cast(
        NDArray[np.uint8], cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )
    jpeg: bytes = convert_numpy_to_jpg(image_rgb)

    assert jpeg[:JPEG_FILE_SIGNATURE_LENGTH] == JPEG_FILE_SIGNATURE
    assert len(jpeg) > 0


def test_create_thermal_plot() -> None:
    thermal_image = tifffile.imread(str(TIFF_PATH))
    plot = create_thermal_plot(thermal_image)

    assert plot.dtype == np.uint8
    assert plot.ndim == RGB_IMAGE_DIMENSIONS
    assert plot.shape[2] == RGB_CHANNEL_COUNT
