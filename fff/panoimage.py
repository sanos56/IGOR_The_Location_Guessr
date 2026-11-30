import os

from io import BytesIO

from pathlib import Path

import requests

from PIL import Image



# --- Parameters ---

PANO_ID = "BbaNxOP8p1S_jZuqk_0rvA"

ZOOM = 3  # Zoom level (Grid size depends on zoom)

TILE_SIZE = 512

OVERLAP = 0.5  # 50% overlap for sliding crops

OUTPUT_DIR = Path("./panorama_output")

CROPS_DIR = OUTPUT_DIR / "crops"



HEADERS = {

    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",

    "Referer": "https://www.google.com/maps/",

}





def fetch_tile(pano_id: str, zoom: int, x: int, y: int) -> Image.Image | None:

    """Fetch a single tile using tactile client parameters to prevent 403 errors."""

    url = f"https://streetviewpixels-pa.googleapis.com/v1/tile?cb_client=maps_sv.tactile&panoid={pano_id}&x={x}&y={y}&zoom={zoom}"

    try:

        res = requests.get(url, headers=HEADERS, timeout=10)

        if res.status_code == 200 and len(res.content) > 0:

            return Image.open(BytesIO(res.content)).convert("RGB")

        else:

            print(f"Tile ({x}, {y}) failed with HTTP Status: {res.status_code}")

    except Exception as e:

        print(f"Error fetching tile ({x}, {y}): {e}")

    return None







def download_and_stitch(pano_id: str, zoom: int) -> Image.Image:

    """Probe dimensions, fetch all tiles in grid, and stitch into a single image."""

    cols = 2**zoom

    rows = 2 ** (zoom - 1)



    canvas = Image.new("RGB", (cols * TILE_SIZE, rows * TILE_SIZE))

    print(f"Downloading tiles for grid ({cols} cols x {rows} rows)...")



    for y in range(rows):

        for x in range(cols):

            tile = fetch_tile(pano_id, zoom, x, y)

            if tile:

                canvas.paste(tile, (x * TILE_SIZE, y * TILE_SIZE))

            else:

                print(f"Blank/Missing tile at ({x}, {y})")



    return canvas





def process_and_crop(canvas: Image.Image):

    """Trim, double horizontally for 360 wraparound, and extract overlapping crops."""

    CROPS_DIR.mkdir(parents=True, exist_ok=True)



    # 1. Base dimensions

    w, h = canvas.size



    # 2. Double image horizontally for continuous wrap-around crops

    doubled = Image.new("RGB", (w * 2, h))

    doubled.paste(canvas, (0, 0))

    doubled.paste(canvas, (w, 0))



    # 3. Extract square crops (size = height)

    crop_size = h

    step = int(crop_size * (1 - OVERLAP))



    x = 0

    crop_idx = 0

    print(f"Extracting {crop_size}x{crop_size} crops (step={step}px)...")



    while x < w:

        crop = doubled.crop((x, 0, x + crop_size, h))

        crop_path = CROPS_DIR / f"crop_{crop_idx:03d}_x{x}.jpg"

        crop.save(crop_path, "JPEG", quality=95)



        is_wrapped = "[wraps]" if (x + crop_size) > w else ""

        print(f"Saved {crop_path.name} {is_wrapped}")



        x += step

        crop_idx += 1







if __name__ == "__main__":

    OUTPUT_DIR.mkdir(exist_ok=True)



    # 1. Download and stitch panorama

    panorama = download_and_stitch(PANO_ID, ZOOM)

    stitched_path = OUTPUT_DIR / "stitched_panorama.jpg"

    panorama.save(stitched_path, "JPEG", quality=95)

    print(f"Saved full panorama to {stitched_path}")



    # 2. Double and extract sliding window crops

    process_and_crop(panorama) 

