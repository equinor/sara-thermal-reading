import json
from unittest.mock import patch

import pytest
from sara_workflows.blob_storage_location import BlobStorageLocation
from sara_workflows.cli_inputs import parse_extras
from sara_workflows.workflow import WorkflowArguments

import convert_main

RAW = {"storageAccount": "raw", "blobContainer": "kaa", "blobName": "a.fff"}
JPG = {"storageAccount": "anon", "blobContainer": "kaa", "blobName": "a.jpg"}
TIFF = {"storageAccount": "anon", "blobContainer": "kaa", "blobName": "a.tiff"}


def handle(extras: dict) -> tuple[dict[str, object], BlobStorageLocation | None]:
    arguments = WorkflowArguments(
        input_locations=[BlobStorageLocation.model_validate(RAW)],
        output_location=BlobStorageLocation.model_validate(JPG),
        extras=convert_main.ExtrasModel.model_validate(extras),
    )
    with patch.object(convert_main, "run_thermal_conversion") as workflow:
        result = convert_main.handle(arguments)
    return result, workflow.call_args.args[2]


def test_handle_passes_tiff_location_and_reports_only_the_output() -> None:
    result, tiff_location = handle({"tiffBlobStorageLocation": TIFF})

    assert tiff_location == BlobStorageLocation.model_validate(TIFF)
    assert result == {
        "outputBlobStorageLocation": BlobStorageLocation.model_validate(JPG)
    }


def test_handle_allows_missing_tiff_location() -> None:
    _, tiff_location = handle({})

    assert tiff_location is None


def test_extras_reject_unknown_fields() -> None:
    with pytest.raises(ValueError, match="preProcessedBlobStorageLocation"):
        parse_extras(
            json.dumps({"preProcessedBlobStorageLocation": TIFF}),
            convert_main.ExtrasModel,
        )
