from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field
from sara_workflows.blob_storage_location import BlobStorageLocation
from sara_workflows.workflow import WorkflowArguments, run_workflow

from sara_thermal_reading.config.settings import settings
from sara_thermal_reading.main_thermal_workflow import run_thermal_reading_workflow


class ImageCoordinate(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    x: float
    y: float


class ExtrasModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    reference_image_blob_storage_location: BlobStorageLocation = Field(
        ...,
        alias="referenceImageBlobStorageLocation",
        description="Reference image the polygon is drawn on",
    )
    reference_polygon: list[ImageCoordinate] = Field(
        ...,
        alias="referencePolygon",
        min_length=3,
        description="At least three {x, y} coordinates on the reference image",
    )


def handle(arguments: WorkflowArguments[ExtrasModel]) -> dict[str, object]:
    reference_image_location = arguments.extras.reference_image_blob_storage_location
    reference_polygon = [
        (point.x, point.y) for point in arguments.extras.reference_polygon
    ]
    trace.get_current_span().set_attributes(
        {
            "reference.image.container": reference_image_location.blob_container,
            "reference.image.blob": reference_image_location.blob_name,
            "reference.polygon.vertex_count": len(reference_polygon),
        }
    )
    return run_thermal_reading_workflow(
        arguments.input_locations[0],
        arguments.output_location,
        reference_image_location,
        reference_polygon,
    )


if __name__ == "__main__":
    run_workflow(
        handle,
        description="Read the temperature inside a reference polygon",
        settings=settings,
        extras_model=ExtrasModel,
        single_image_analyzer="sara-thermal-reading",
    )
