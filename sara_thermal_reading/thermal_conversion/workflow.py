import logging
from enum import Enum
from typing import Optional

from sara_workflows.blob_io import (
    build_blob_service_client,
    download_blob_to_bytes,
    upload_bytes_to_blob,
    validate_locations,
)
from sara_workflows.blob_storage_location import BlobStorageLocation

from sara_thermal_reading.config.settings import settings
from sara_thermal_reading.thermal_conversion.convert_mono16 import (
    convert_mono16_bytes_to_png_bytes,
)
from sara_thermal_reading.thermal_conversion.thermal_convert import (
    convert_and_upload_thermal_image,
)

logger = logging.getLogger(__name__)


class ConversionType(Enum):
    MONO16 = "MONO16"
    THERMAL_IMAGE = "THERMAL_IMAGE"


def determine_conversion_type(blob_name: str) -> ConversionType:
    suffix = blob_name.split(".")[-1].lower().strip()
    match suffix:
        case "mono16":
            return ConversionType.MONO16
        case "fff" | "tif" | "tiff":
            return ConversionType.THERMAL_IMAGE
        case _:
            raise ValueError(f"Unsupported file type: {suffix}")


def run_thermal_conversion(
    raw_location: BlobStorageLocation,
    output_location: BlobStorageLocation,
    tiff_location: Optional[BlobStorageLocation],
) -> None:
    """Convert a raw thermal blob to a viewable image in the anonymized account.

    FFF/TIFF input writes a temperature TIFF to ``tiff_location`` and a heatmap
    JPEG to ``output_location``. mono16 input writes a normalized PNG to
    ``output_location`` and no TIFF.
    """
    conversion_type = determine_conversion_type(raw_location.blob_name)
    logger.info(f"Conversion type: {conversion_type}")

    if conversion_type is ConversionType.THERMAL_IMAGE and tiff_location is None:
        raise ValueError(
            "FFF/TIFF conversion requires 'tiffBlobStorageLocation' in extras."
        )
    if conversion_type is ConversionType.MONO16 and tiff_location is not None:
        logger.debug(
            "mono16 conversion writes no TIFF; ignoring tiffBlobStorageLocation."
        )
        tiff_location = None

    validate_locations(
        [raw_location],
        [output_location] + ([tiff_location] if tiff_location else []),
        settings.SOURCE_STORAGE_ACCOUNT,
        settings.DESTINATION_STORAGE_ACCOUNT,
    )

    src_blob_service_client = build_blob_service_client(
        settings.SOURCE_STORAGE_ACCOUNT, settings.SOURCE_STORAGE_CONNECTION_STRING
    )
    dst_blob_service_client = build_blob_service_client(
        settings.DESTINATION_STORAGE_ACCOUNT,
        settings.DESTINATION_STORAGE_CONNECTION_STRING,
    )

    if conversion_type is ConversionType.MONO16:
        raw = download_blob_to_bytes(src_blob_service_client, raw_location)
        upload_bytes_to_blob(
            dst_blob_service_client,
            output_location,
            convert_mono16_bytes_to_png_bytes(raw),
            content_type="image/png",
        )
        logger.info(f"Converted mono16 image uploaded to {output_location}")
        return

    assert tiff_location is not None
    convert_and_upload_thermal_image(
        raw_data_storage_location=raw_location,
        pre_processed_storage_location=tiff_location,
        anonymized_storage_location=output_location,
        src_blob_service_client=src_blob_service_client,
        dst_blob_service_client=dst_blob_service_client,
        is_fff=raw_location.blob_name.lower().endswith(".fff"),
    )
