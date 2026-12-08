# SARA Thermal Reading

The **SARA Thermal Reading** provides an automated process to get the temerature in a chosen polygon in a thermal image.

The same image also converts raw thermal files to viewable images, see [Thermal conversion](#thermal-conversion).

## Thermal conversion

`convert_main.py` is a second entrypoint in the same image, run by SARA's `thermal-conversion` workflow
(`python3 convert_main.py`). It takes the same
`--input-blob-storage-locations`, `--output-blob-storage-location`, `--extras` and
`--result-output-file` options as `main.py`, and picks the conversion from the input extension:

| Input            | Written to `--output-blob-storage-location` | Written to `tiffBlobStorageLocation`         |
| ---------------- | ------------------------------------------- | -------------------------------------------- |
| `.fff`           | Heatmap JPEG                                | Temperature TIFF (°C, float32)               |
| `.tif` / `.tiff` | Heatmap JPEG                                | The input TIFF, unchanged                    |
| `.mono16`        | Min-max normalized 8-bit PNG                | Nothing                                      |

`tiffBlobStorageLocation` in `--extras` is required for FFF and TIFF input and ignored for mono16.
The result file contains `outputBlobStorageLocation`. The input must be in `SOURCE_STORAGE_ACCOUNT` (raw) and the outputs in
`DESTINATION_STORAGE_ACCOUNT` (anonymized). Thermal images are not person-masked.

```bash
python3 convert_main.py \
  --input-blob-storage-locations '[{"storageAccount": "raw", "blobContainer": "kaa", "blobName": "thermal.fff"}]' \
  --output-blob-storage-location '{"storageAccount": "anon", "blobContainer": "kaa", "blobName": "thermal.jpg"}' \
  --extras '{"tiffBlobStorageLocation": {"storageAccount": "anon", "blobContainer": "kaa", "blobName": "thermal.tiff"}}' \
  --result-output-file /tmp/result.json
```

To convert an `.fff` blob to `.tiff` in the same container with your `az login` identity:

```bash
uv run convert-fff-to-tiff --storage-account "$STORAGE_ACCOUNT" --container "$BLOB_CONTAINER" --filename "thermal/session-001.fff"
```

## Dependencies

The dependencies used for this package are listed in `pyproject.toml` and pinned in `uv.lock`. This ensures our builds are predictable and deterministic. This project uses [uv](https://docs.astral.sh/uv/) for dependency management:

```
uv lock
```

To update the dependencies to the latest versions, run:

```
uv lock --upgrade
```

### Setup

Thermal reading needs a reference TIFF image in blob storage and a reference polygon supplied by SARA.
SARA stores polygon coordinates in its database and passes them directly in `--extras`:

```json
{
  "referenceImageBlobStorageLocation": {
    "storageAccount": "saradevthermalref",
    "blobContainer": "kaa",
    "blobName": "thermal-references/KAA/thermal-tag-1/reference_image.tiff"
  },
  "referencePolygon": [{"x": 287, "y": 137}, {"x": 277, "y": 186}, {"x": 360, "y": 194}]
}
```

The polygon must contain at least three points with finite numeric `x` and `y` values
in reference-image pixel coordinates. Fractional coordinates are supported.
The workflow no longer accepts `referencePolygonBlobStorageLocation` or downloads a polygon blob.

### Install locally

Install with `uv sync --extra dev`

### Run tests

Run tests with `uv run pytest .`

### Example .env.example

```bash
SOURCE_STORAGE_CONNECTION_STRING=DefaultEndpointsProtocol=ht ...
DESTINATION_STORAGE_CONNECTION_STRING=DefaultEndpointsProtocol=ht ...
REFERENCE_STORAGE_CONNECTION_STRING=ht ...

```

## Dev utils

### Create reference polygon

Draw a polygon on a local thermal TIFF image and save it as JSON

```bash
python utils_cli.py create-polygon-local --image-path path/to/image.tiff --output-path reference_polygon.json
```

### Plot reference polygon local files

```bash
python utils_cli.py plot-thermal path/to/image.tiff --polygon-json-path path/to/reference_polygon.json
```

### Run local workflow with example data

```bash
python utils_cli.py run-fff-workflow --polygon-path example-data/asset-example/polygon.json --reference-image-path example-data/asset-example/thermal_image.tiff
```

## Pipeline Diagram

```mermaid
graph TD
    subgraph Inputs
        A[Source Thermal Image]
        C[Reference Thermal Image]
        B[Inline Reference Polygon]
    end

    subgraph Preprocessing
        D[Normalize temp range]
        E[Convert to uint8]
        F[CLAHE]
    end

    subgraph "Image Matching & Alignment"
        G["Phase Corr. + Hanning window"]
        H["Translation (dx, dy)"]
        J["Shift polygon by (dx, dy)"]
    end

    subgraph "Temperature Extraction"
        K["Create mask from polygon"]
        L[Apply mask to source image]
        M["Percentile(pixels, 95)"]
    end

    A --> D
    C --> D
    D --> E --> F
    F -->|"preprocessed source"| G
    F -->|"preprocessed reference"| G
    G --> H
    H --> J
    B --> J
    J --> K
    A -->|"raw float64 (°C)"| L
    K --> L --> M

    M --> N([P95 Temperature Output])
```


