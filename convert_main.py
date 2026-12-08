import json
import logging
from pathlib import Path
from typing import Optional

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
from sara_thermal_reading.thermal_conversion.workflow import run_thermal_conversion

setup_logger()
logger = logging.getLogger(__name__)
setup_open_telemetry(settings.OTEL_SERVICE_NAME, settings.OTEL_EXPORTER_OTLP_ENDPOINT)
tracer = trace.get_tracer(settings.OTEL_SERVICE_NAME)


class ExtrasModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    tiff_blob_storage_location: Optional[BlobStorageLocation] = Field(
        default=None, alias="tiffBlobStorageLocation"
    )


app = typer.Typer()


@app.command()
def run_thermal_conversion_cli(
    input_blob_storage_locations: str = typer.Option(
        ...,
        help=(
            "JSON array with exactly one entry: the raw thermal blob "
            "(.fff, .tif, .tiff or .mono16)."
        ),
    ),
    output_blob_storage_location: str = typer.Option(
        ...,
        help=(
            "JSON object describing the destination blob for the viewable image "
            "(heatmap JPEG for FFF/TIFF, normalized PNG for mono16)."
        ),
    ),
    extras: str = typer.Option(
        ...,
        help=(
            "JSON object. FFF/TIFF input requires 'tiffBlobStorageLocation', where "
            "the temperature TIFF is written. Ignored for mono16."
        ),
    ),
    result_output_file: str = typer.Option(
        "/tmp/result.json",
        help=(
            "Path to write the workflow result JSON to. Contains "
            "'outputBlobStorageLocation'."
        ),
    ),
) -> None:
    try:
        raw_location = parse_input_blob_storage_locations(
            input_blob_storage_locations,
            BlobStorageLocation,
            single_image_analyzer="sara-thermal-reading conversion",
        )[0]
        output_location = parse_output_blob_storage_location(
            output_blob_storage_location, BlobStorageLocation
        )
        parsed_extras = parse_extras(extras, ExtrasModel)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    tiff_location = parsed_extras.tiff_blob_storage_location

    with tracer.start_as_current_span(
        "cli.run_conversion",
        attributes={
            "src.container": raw_location.blob_container,
            "src.blob": raw_location.blob_name,
            "dst.container": output_location.blob_container,
            "dst.blob": output_location.blob_name,
            "tiff.blob": tiff_location.blob_name if tiff_location else "None",
        },
    ) as span:
        try:
            run_thermal_conversion(raw_location, output_location, tiff_location)
        except Exception as e:
            span.record_exception(e)
            span.set_status(Status(StatusCode.ERROR))
            raise

    result = {"outputBlobStorageLocation": output_location.model_dump(by_alias=True)}
    Path(result_output_file).write_text(json.dumps(result))


if __name__ == "__main__":
    app()
