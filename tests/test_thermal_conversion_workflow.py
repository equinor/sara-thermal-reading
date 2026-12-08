import io
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

import numpy as np
import pytest
import tifffile
from sara_workflows.blob_storage_location import BlobStorageLocation

from sara_thermal_reading.thermal_conversion import workflow
from sara_thermal_reading.thermal_conversion.workflow import (
    ConversionType,
    determine_conversion_type,
    run_thermal_conversion,
)

TEST_DATA = Path(__file__).parent / "test_data"
RAW, ANON = "rawaccount", "anonaccount"


class FakeBlob:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def readall(self) -> bytes:
        return self.data


class FakeBlobClient:
    def __init__(self, store: dict, key: tuple[str, str]) -> None:
        self.store, self.key = store, key

    def download_blob(self) -> FakeBlob:
        return FakeBlob(self.store[self.key][0])

    def upload_blob(self, data: bytes, overwrite: bool, content_settings: Any) -> None:
        self.store[self.key] = (data, content_settings.content_type)


class FakeBlobServiceClient:
    def __init__(self) -> None:
        self.blobs: dict[tuple[str, str], tuple[bytes, str]] = {}

    def get_blob_client(self, container: str, blob: str) -> FakeBlobClient:
        return FakeBlobClient(self.blobs, (container, blob))


@pytest.fixture
def accounts() -> Iterator[dict[str, FakeBlobServiceClient]]:
    clients = {RAW: FakeBlobServiceClient(), ANON: FakeBlobServiceClient()}
    with (
        patch.object(workflow.settings, "SOURCE_STORAGE_ACCOUNT", RAW),
        patch.object(workflow.settings, "DESTINATION_STORAGE_ACCOUNT", ANON),
        patch.object(
            workflow,
            "build_blob_service_client",
            lambda account, _connection_string: clients[account],
        ),
    ):
        yield clients


def location(account: str, blob_name: str) -> BlobStorageLocation:
    return BlobStorageLocation(
        storageAccount=account, blobContainer="kaa", blobName=blob_name
    )


@pytest.mark.parametrize(
    "blob_name, expected",
    [
        ("a.mono16", ConversionType.MONO16),
        ("path/a.b.MONO16", ConversionType.MONO16),
        ("a.fff", ConversionType.THERMAL_IMAGE),
        ("a.FFF", ConversionType.THERMAL_IMAGE),
        ("a.tif", ConversionType.THERMAL_IMAGE),
        ("a.TIFF", ConversionType.THERMAL_IMAGE),
    ],
)
def test_determine_conversion_type(blob_name: str, expected: ConversionType) -> None:
    assert determine_conversion_type(blob_name) is expected


@pytest.mark.parametrize("blob_name", ["a.jpg", "a.png", "a.mp4", "a"])
def test_determine_conversion_type_rejects_other_files(blob_name: str) -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        determine_conversion_type(blob_name)


def test_fff_writes_temperature_tiff_and_heatmap_jpeg(
    accounts: dict[str, FakeBlobServiceClient],
) -> None:
    accounts[RAW].blobs["kaa", "a.fff"] = (
        (TEST_DATA / "test_fff_formatted_image.fff").read_bytes(),
        "",
    )

    run_thermal_conversion(
        location(RAW, "a.fff"), location(ANON, "a.jpg"), location(ANON, "a.tiff")
    )

    tiff, tiff_type = accounts[ANON].blobs["kaa", "a.tiff"]
    assert tiff_type == "image/tiff"
    assert tifffile.imread(io.BytesIO(tiff)).dtype == np.float32
    jpeg, jpeg_type = accounts[ANON].blobs["kaa", "a.jpg"]
    assert jpeg_type == "image/jpeg"
    assert jpeg[:2] == b"\xff\xd8"


def test_tiff_input_is_copied_unchanged(
    accounts: dict[str, FakeBlobServiceClient],
) -> None:
    tiff = (TEST_DATA / "test_thermal_image.tiff").read_bytes()
    accounts[RAW].blobs["kaa", "a.tif"] = (tiff, "")

    run_thermal_conversion(
        location(RAW, "a.tif"), location(ANON, "a.jpg"), location(ANON, "a.tiff")
    )

    assert accounts[ANON].blobs["kaa", "a.tiff"] == (tiff, "image/tiff")
    assert ("kaa", "a.jpg") in accounts[ANON].blobs


def test_mono16_writes_png_only_and_ignores_tiff_location(
    accounts: dict[str, FakeBlobServiceClient],
) -> None:
    accounts[RAW].blobs["kaa", "a.mono16"] = (bytes(32), "")

    run_thermal_conversion(
        location(RAW, "a.mono16"), location(ANON, "a.jpg"), location(ANON, "a.tiff")
    )

    assert list(accounts[ANON].blobs) == [("kaa", "a.jpg")]
    png, content_type = accounts[ANON].blobs["kaa", "a.jpg"]
    assert content_type == "image/png"
    assert png.startswith(b"\x89PNG")


def test_fff_without_tiff_location_fails_before_any_io(
    accounts: dict[str, FakeBlobServiceClient],
) -> None:
    with pytest.raises(ValueError, match="tiffBlobStorageLocation"):
        run_thermal_conversion(location(RAW, "a.fff"), location(ANON, "a.jpg"), None)

    assert not accounts[ANON].blobs


@pytest.mark.parametrize(
    "raw, output, tiff",
    [
        (location(ANON, "a.fff"), location(ANON, "a.jpg"), location(ANON, "a.tiff")),
        (location(RAW, "a.fff"), location(RAW, "a.jpg"), location(ANON, "a.tiff")),
        (location(RAW, "a.fff"), location(ANON, "a.jpg"), location(RAW, "a.tiff")),
    ],
)
def test_rejects_locations_in_wrong_account(
    accounts: dict[str, FakeBlobServiceClient],
    raw: BlobStorageLocation,
    output: BlobStorageLocation,
    tiff: BlobStorageLocation,
) -> None:
    with pytest.raises(ValueError, match="does not match the expected account"):
        run_thermal_conversion(raw, output, tiff)
