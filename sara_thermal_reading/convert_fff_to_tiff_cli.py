import argparse
import logging

from azure.identity import AzureCliCredential
from azure.storage.blob import BlobServiceClient
from sara_workflows.blob_io import download_blob_to_bytes, upload_bytes_to_blob
from sara_workflows.blob_storage_location import BlobStorageLocation
from sara_workflows.logger import setup_logger

setup_logger()

logger = logging.getLogger(__name__)


def build_tiff_blob_name(blob_name: str) -> str:
    if not blob_name.lower().endswith(".fff"):
        raise ValueError("filename must end with .fff")
    return f"{blob_name[:-4]}.tiff"


def build_account_url(storage_account: str) -> str:
    return f"https://{storage_account}.blob.core.windows.net"


def convert_blob(storage_account: str, container: str, filename: str) -> str:
    from sara_thermal_reading.thermal_conversion.thermal_convert import (
        convert_fff_to_tiff_bytes,
    )

    source_location = BlobStorageLocation(
        storageAccount=storage_account,
        blobContainer=container,
        blobName=filename,
    )
    destination_location = BlobStorageLocation(
        storageAccount=storage_account,
        blobContainer=container,
        blobName=build_tiff_blob_name(filename),
    )

    blob_service_client = BlobServiceClient(
        account_url=build_account_url(storage_account),
        credential=AzureCliCredential(),
    )

    raw_bytes = download_blob_to_bytes(blob_service_client, source_location)
    tiff_bytes = convert_fff_to_tiff_bytes(raw_bytes)
    upload_bytes_to_blob(
        blob_service_client,
        destination_location,
        tiff_bytes,
        content_type="image/tiff",
    )

    logger.info("Converted %s to %s", source_location, destination_location)
    return destination_location.blob_name


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert an .fff blob to .tiff in the same blob container"
    )
    parser.add_argument("--storage-account", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--filename", required=True)
    args = parser.parse_args()

    destination_blob_name = convert_blob(
        storage_account=args.storage_account,
        container=args.container,
        filename=args.filename,
    )
    logger.info("Uploaded TIFF blob: %s", destination_blob_name)


if __name__ == "__main__":
    main()
