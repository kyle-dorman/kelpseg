# Predict kelp on four-band Planet TIFFs

Generate kelp probability maps and masks from four-band Planet GeoTIFFs using
the trained RGB+NIR model.

## 1. Clone and install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) before
cloning the repository.

```bash
git clone https://github.com/kyle-dorman/kelpseg.git
cd kelpseg
uv python install 3.12
uv sync --python 3.12 --frozen
```

## 2. Download the model

Download the [four-band model bundle from UCLA Box](https://ucla.app.box.com/folder/437401362130)
and extract the download if it is a ZIP. Keep `model.json` and `weights.pt`
together in the same folder.

## 3. List your TIFFs

The command lists `.tif` and `.tiff` files directly in the folder and creates a
new CSV.

Set `KELPSEG_IMAGE_DIR` to the folder containing your TIFFs and
`KELPSEG_SOURCES_CSV` to the path where you want to save `sources.csv`.
Use forward slashes in Windows paths, such as `C:/kelp/tiffs`. Then run the
script from the repository in Windows PowerShell or a macOS/Linux terminal.

```text
uv run --frozen python -c "
BAND_ORDER = 'blue;green;red;nir'
KELPSEG_IMAGE_DIR = '/path/to/your/tiffs'
KELPSEG_SOURCES_CSV = '/path/to/sources.csv'

import csv
import sys
from pathlib import Path

image_root = Path(KELPSEG_IMAGE_DIR)
files = sorted(
    path for path in image_root.iterdir()
    if path.is_file() and path.suffix.lower() in ('.tif', '.tiff')
)
if not files:
    sys.exit(f'No TIFFs found in {image_root}')

with open(KELPSEG_SOURCES_CSV, 'x', newline='', encoding='utf-8') as stream:
    writer = csv.writer(stream)
    writer.writerow(['source_key', 'image', 'band_names'])
    for number, path in enumerate(files, start=1):
        writer.writerow([f'scene_{number:03d}', path.name, BAND_ORDER])
"
```

Set `BAND_ORDER` to the order stored in the TIFFs, such as `red;green;blue;nir`
for red, green, blue, NIR. For mixed band orders, edit the individual CSV rows.

The input TIFFs must be `uint16` GeoTIFFs with an internal CRS and transform.
They must declare **`nodata=0`** and store zero in all four bands at nodata pixels.

## 4. Copy the prediction recipe

Save this as `predict.toml` beside `sources.csv`. Replace the three example
paths. Set `model` to the folder containing `model.json` and `weights.pt`, and
choose an output directory that does not exist yet.

```toml
model = "/path/to/downloaded/model"
manifest = "sources.csv"
image_root = "/path/to/your/tiffs"
output = "/path/to/new/predictions"
device = "cpu"
```

Keep `device = "cpu"` for macOS and CPU runs on Windows or Linux. Use
`device = "cuda"` on a machine with an NVIDIA GPU and CUDA-enabled PyTorch.
Use forward slashes for Windows paths in TOML, for example `C:/kelp/tiffs`.

## 5. Run prediction

From the repository, run prediction with the path to your recipe.

```bash
uv run --frozen kelpseg predict --recipe "/path/to/predict.toml"
```

For the first source, the output folder contains `probabilities/scene_001.tif`
and `masks/scene_001.tif`. Mask values are `0` for background, `1` for kelp, and
`255` for no prediction.
