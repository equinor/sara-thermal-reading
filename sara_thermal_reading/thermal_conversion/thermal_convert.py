import io
import logging
from typing import Any, cast

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from azure.storage.blob import BlobServiceClient
from numpy.typing import NDArray
from sara_workflows.blob_io import download_blob_to_bytes, upload_bytes_to_blob
from sara_workflows.blob_storage_location import BlobStorageLocation

from sara_thermal_reading.file_io.fff_loader import load_fff_from_bytes

logger = logging.getLogger(__name__)

matplotlib.use("Agg")


def convert_fff_to_tiff_bytes(raw: bytes) -> bytes:
    thermal_image = load_fff_from_bytes(data=raw)
    buf = io.BytesIO()
    tifffile.imwrite(buf, thermal_image.astype(np.float32))
    return buf.getvalue()


def create_thermal_plot(thermal_image: np.ndarray) -> NDArray[np.uint8]:
    fig = plt.figure(figsize=(10, 8))

    plt.imshow(thermal_image, cmap="RdYlBu_r", aspect="auto")
    plt.colorbar(label="Temperature (°C)")
    plt.axis("off")
    plt.tight_layout()

    fig.canvas.draw()

    data = np.asarray(cast(Any, fig.canvas).buffer_rgba())
    rgb: NDArray[np.uint8] = cast(NDArray[np.uint8], data[:, :, :3])

    plt.close(fig)
    return rgb


def convert_numpy_to_jpg(image: NDArray[np.uint8]) -> bytes:
    if image.ndim == 3 and image.shape[2] == 3:
        image = cast(NDArray[np.uint8], cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    success, jpeg = cv2.imencode(".jpg", image)
    if not success:
        raise ValueError("Failed to encode JPG")

    return jpeg.tobytes()


def create_thermal_jpeg(tiff: bytes) -> bytes:
    """Load thermal data from TIFF bytes, create a heatmap plot, return JPEG bytes."""
    thermal_image: NDArray[np.float32] = tifffile.imread(io.BytesIO(tiff))
    thermal_plot: NDArray[np.uint8] = create_thermal_plot(thermal_image=thermal_image)
    return convert_numpy_to_jpg(image=thermal_plot)


def upload_thermal_outputs(
    tiff: bytes,
    jpeg: bytes,
    pre_processed_location: BlobStorageLocation,
    anonymized_location: BlobStorageLocation,
    blob_service_client: BlobServiceClient,
) -> None:
    """Upload TIFF to pre-processed storage and JPEG to anonymized storage."""
    upload_bytes_to_blob(
        blob_service_client=blob_service_client,
        blob_storage_location=pre_processed_location,
        data=tiff,
        content_type="image/tiff",
    )
    logger.info(
        f"Converted TIFF uploaded to pre-processed storage: {pre_processed_location}"
    )

    upload_bytes_to_blob(
        blob_service_client=blob_service_client,
        blob_storage_location=anonymized_location,
        data=jpeg,
        content_type="image/jpeg",
    )
    logger.info(
        "Converted thermal image plot uploaded to destination storage account: "
        f"{anonymized_location}"
    )


def convert_and_upload_thermal_image(
    raw_data_storage_location: BlobStorageLocation,
    pre_processed_storage_location: BlobStorageLocation,
    anonymized_storage_location: BlobStorageLocation,
    src_blob_service_client: BlobServiceClient,
    dst_blob_service_client: BlobServiceClient,
    is_fff: bool,
) -> None:
    logger.info("Processing thermal image")

    raw: bytes = download_blob_to_bytes(
        blob_service_client=src_blob_service_client,
        blob_storage_location=raw_data_storage_location,
    )
    tiff: bytes = convert_fff_to_tiff_bytes(raw=raw) if is_fff else raw
    jpeg: bytes = create_thermal_jpeg(tiff=tiff)

    upload_thermal_outputs(
        tiff=tiff,
        jpeg=jpeg,
        pre_processed_location=pre_processed_storage_location,
        anonymized_location=anonymized_storage_location,
        blob_service_client=dst_blob_service_client,
    )
