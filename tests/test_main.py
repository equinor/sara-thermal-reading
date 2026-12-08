import json
from unittest.mock import patch

import pytest
from sara_workflows.blob_storage_location import BlobStorageLocation
from sara_workflows.cli_inputs import parse_extras
from sara_workflows.workflow import WorkflowArguments

import main

LOCATION = {
    "storageAccount": "account",
    "blobContainer": "kaa",
    "blobName": "image.tiff",
}


def test_handle_passes_inline_polygon_to_workflow() -> None:
    polygon = [{"x": 287.5, "y": 137}, {"x": 277, "y": 186}, {"x": 360, "y": 194}]
    location = BlobStorageLocation.model_validate(LOCATION)
    extras = main.ExtrasModel.model_validate(
        {"referenceImageBlobStorageLocation": LOCATION, "referencePolygon": polygon}
    )

    with patch.object(main, "run_thermal_reading_workflow") as workflow:
        main.handle(
            WorkflowArguments(
                input_locations=[location], output_location=location, extras=extras
            )
        )

    workflow.assert_called_once()
    assert workflow.call_args.args[3] == [(287.5, 137), (277, 186), (360, 194)]


@pytest.mark.parametrize(
    "polygon",
    [
        [],
        [{"x": 0, "y": 0}, {"x": 1, "y": 1}],
        [{"x": 0, "y": 0}, {"x": 1, "y": 1}, {"x": float("nan"), "y": 2}],
        [{"x": 0, "y": 0}, {"x": 1, "y": 1}, {"x": 2}],
    ],
)
def test_extras_reject_invalid_inline_polygon(polygon: list[dict[str, float]]) -> None:
    extras = {
        "referenceImageBlobStorageLocation": LOCATION,
        "referencePolygon": polygon,
    }

    with pytest.raises(ValueError, match="referencePolygon"):
        parse_extras(json.dumps(extras), main.ExtrasModel)
