import numpy as np

from sara_thermal_reading.thermal_conversion.convert_mono16 import (
    convert_mono16_bytes_to_png_bytes,
    read_mono16_image_from_bytes,
)


def test_read_mono16_image_from_bytes() -> None:
    width, height = 4, 4
    total_pixels = width * height
    synthetic_data = (np.arange(total_pixels, dtype=np.uint16)).tobytes()

    result = read_mono16_image_from_bytes(synthetic_data)

    assert result.shape == (height, width)
    assert np.all(result.flatten() == np.arange(total_pixels, dtype=np.uint16))


def test_convert_mono16_bytes_to_png_bytes() -> None:
    width, height = 4, 4
    total_pixels = width * height
    synthetic_data = (np.arange(total_pixels, dtype=np.uint16)).tobytes()

    png_bytes = convert_mono16_bytes_to_png_bytes(synthetic_data)

    assert png_bytes is not None
    assert len(png_bytes) > 0


def test_convert_specific_values_to_expected_png_bytes() -> None:
    synthetic_data = np.array([1, 2, 3, 4], dtype=np.uint16).tobytes()

    # Made this to ensure same behavior during refactoring
    # Can be removed in the future
    expected_png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x02\x00\x00\x00\x02"
        b"\x08\x00\x00\x00\x00W\xddR\xf8\x00\x00\x00\x0eIDAT\x08\x1dcd\x08e"
        b"\\\x15\n\x00\x03\x0c\x01W\x94\xf7\xd1\x14\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    png_bytes = convert_mono16_bytes_to_png_bytes(synthetic_data)

    assert (
        png_bytes == expected_png_bytes
    ), "The PNG bytes do not match the expected output."
