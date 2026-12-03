import logging

import typer
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, ConfigDict, Field
from sara_workflows.blob_storage_location import BlobStorageLocation
from sara_workflows.cli_inputs import (
    parse_extras,
    parse_input_blob_storage_locations,
    parse_output_blob_storage_location,
)
from sara_workflows.logger import setup_logger
from sara_workflows.open_telemetry import setup_open_telemetry

from sara_thermal_reading.config.settings import settings
from sara_thermal_reading.main_thermal_workflow import run_thermal_reading_workflow

setup_logger()
logger = logging.getLogger(__name__)
setup_open_telemetry(settings.OTEL_SERVICE_NAME, settings.OTEL_EXPORTER_OTLP_ENDPOINT)
tracer = trace.get_tracer(settings.OTEL_SERVICE_NAME)


class ImageCoordinate(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    x: float
    y: float


class ExtrasModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    reference_image_blob_storage_location: BlobStorageLocation = Field(
        ..., alias="referenceImageBlobStorageLocation"
    )
    reference_polygon: list[ImageCoordinate] = Field(
        ..., alias="referencePolygon", min_length=3
    )


app = typer.Typer()


@app.command()
def run_thermal_reading(
    input_blob_storage_locations: str = typer.Option(
        ...,
        help=(
            "JSON array of blob locations to analyze. sara-thermal-reading "
            "is a single-image analyzer, so the array must contain exactly "
            "one entry."
        ),
    ),
    output_blob_storage_location: str = typer.Option(
        ...,
        help="JSON object describing the destination blob for the visualized image.",
    ),
    extras: str = typer.Option(
        ...,
        help=(
            "JSON object with extra per-workflow parameters. For "
            "sara-thermal-reading, must contain "
            "'referenceImageBlobStorageLocation' and "
            "'referencePolygon' (at least three {x, y} coordinate objects)."
        ),
    ),
    result_output_file: str = typer.Option(
        "/tmp/result.json",
        help=(
            "Path to write the workflow result JSON to. The file is created "
            "after the workflow succeeds and contains 'temperature' (float)."
        ),
    ),
) -> None:
    try:
        anonymized_location = parse_input_blob_storage_locations(
            input_blob_storage_locations,
            BlobStorageLocation,
            single_image_analyzer="sara-thermal-reading",
        )[0]
        visualized_location = parse_output_blob_storage_location(
            output_blob_storage_location, BlobStorageLocation
        )
        parsed_extras = parse_extras(extras, ExtrasModel)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    reference_image_location = parsed_extras.reference_image_blob_storage_location
    reference_polygon = [
        (point.x, point.y) for point in parsed_extras.reference_polygon
    ]

    with tracer.start_as_current_span(
        "cli.run",
        attributes={
            "src.container": anonymized_location.blob_container,
            "src.blob": anonymized_location.blob_name,
            "dst.container": visualized_location.blob_container,
            "dst.blob": visualized_location.blob_name,
            "reference.image.container": reference_image_location.blob_container,
            "reference.image.blob": reference_image_location.blob_name,
            "reference.polygon.vertex_count": len(reference_polygon),
        },
    ) as span:
        try:
            run_thermal_reading_workflow(
                anonymized_location,
                visualized_location,
                reference_image_location,
                reference_polygon,
                result_output_file,
            )
        except Exception as e:
            span.record_exception(e)
            span.set_status(Status(StatusCode.ERROR))
            raise


if __name__ == "__main__":
    app()
