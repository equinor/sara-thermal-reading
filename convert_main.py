from typing import Optional

from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field
from sara_workflows.blob_storage_location import BlobStorageLocation
from sara_workflows.workflow import WorkflowArguments, run_workflow

from sara_thermal_reading.config.settings import settings
from sara_thermal_reading.thermal_conversion.workflow import run_thermal_conversion


class ExtrasModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    tiff_blob_storage_location: Optional[BlobStorageLocation] = Field(
        default=None,
        alias="tiffBlobStorageLocation",
        description="Where the temperature TIFF is written; required for FFF/TIFF input",
    )


def handle(arguments: WorkflowArguments[ExtrasModel]) -> dict[str, object]:
    tiff_location = arguments.extras.tiff_blob_storage_location
    trace.get_current_span().set_attribute(
        "tiff.blob", tiff_location.blob_name if tiff_location else "None"
    )
    run_thermal_conversion(
        arguments.input_locations[0], arguments.output_location, tiff_location
    )
    return {"outputBlobStorageLocation": arguments.output_location}


if __name__ == "__main__":
    run_workflow(
        handle,
        description="Convert a raw thermal image to a viewable image",
        settings=settings,
        extras_model=ExtrasModel,
        single_image_analyzer="sara-thermal-reading conversion",
    )
