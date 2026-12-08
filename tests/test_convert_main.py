import json
from pathlib import Path
from unittest.mock import patch

import pytest
from sara_workflows.blob_storage_location import BlobStorageLocation
from typer.testing import CliRunner, Result

with patch("sara_workflows.open_telemetry.setup_open_telemetry"):
    import convert_main

RAW = {"storageAccount": "raw", "blobContainer": "kaa", "blobName": "a.fff"}
JPG = {"storageAccount": "anon", "blobContainer": "kaa", "blobName": "a.jpg"}
TIFF = {"storageAccount": "anon", "blobContainer": "kaa", "blobName": "a.tiff"}


def invoke(
    tmp_path: Path, extras: dict, inputs: list[dict] | None = None
) -> tuple[Result, dict | None, list]:
    result_file = tmp_path / "result.json"
    with patch.object(convert_main, "run_thermal_conversion") as workflow:
        result = CliRunner().invoke(
            convert_main.app,
            [
                "--input-blob-storage-locations",
                json.dumps([RAW] if inputs is None else inputs),
                "--output-blob-storage-location",
                json.dumps(JPG),
                "--extras",
                json.dumps(extras),
                "--result-output-file",
                str(result_file),
            ],
        )
    written = json.loads(result_file.read_text()) if result_file.exists() else None
    return result, written, workflow.call_args_list


def test_passes_tiff_location_and_reports_only_the_output(tmp_path: Path) -> None:
    result, written, calls = invoke(tmp_path, {"tiffBlobStorageLocation": TIFF})

    assert result.exit_code == 0, result.output
    assert calls[0].args[2] == BlobStorageLocation.model_validate(TIFF)
    assert written == {"outputBlobStorageLocation": JPG}


def test_allows_missing_tiff_location(tmp_path: Path) -> None:
    result, written, calls = invoke(tmp_path, {})

    assert result.exit_code == 0, result.output
    assert calls[0].args[2] is None
    assert written == {"outputBlobStorageLocation": JPG}


@pytest.mark.parametrize(
    "extras, inputs",
    [
        ({"preProcessedBlobStorageLocation": TIFF}, None),
        ({}, []),
        ({}, [RAW, RAW]),
    ],
)
def test_rejects_invalid_arguments(
    tmp_path: Path, extras: dict, inputs: list[dict] | None
) -> None:
    result, written, calls = invoke(tmp_path, extras, inputs=inputs)

    assert result.exit_code == 2
    assert not calls
    assert written is None
