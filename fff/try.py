import json
import os
from io import BytesIO
from pathlib import Path
import requests
from PIL import Image
from streetlevel import streetview

# --- Configuration ---
JSON_INPUT_FILE = "CPS5000-2.json"
OUTPUT_DIR = Path("./output_pairs")
MAX_LIMIT = 10000  # Maximum allowed limit per execution run
START_ITEM = 4000  # 1-based item number to start processing from
ZOOM = 3  # Zoom level (8x4 grid of 512px tiles)
TILE_SIZE = 512

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": "https://www.google.com/maps/",
}


def fetch_tile(pano_id: str, zoom: int, x: int, y: int) -> Image.Image | None:
    """Fetch a single tile from Google Street View."""
    url = f"https://streetviewpixels-pa.googleapis.com/v1/tile?cb_client=maps_sv.tactile&panoid={pano_id}&x={x}&y={y}&zoom={zoom}"
    try:
        res = requests.get(url, headers=HEADERS, timeout=5)
        if res.status_code == 200 and len(res.content) > 0:
            return Image.open(BytesIO(res.content)).convert("RGB")
    except Exception as e:
        print(f"  Error fetching tile ({x}, {y}): {e}")
    return None


def download_and_stitch(pano_id: str, zoom: int) -> Image.Image:
    """Download grid tiles and stitch into a full equirectangular image."""
    cols = 2**zoom
    rows = 2 ** (zoom - 1)
    canvas = Image.new("RGB", (cols * TILE_SIZE, rows * TILE_SIZE))

    for y in range(rows):
        for x in range(cols):
            tile = fetch_tile(pano_id, zoom, x, y)
            if tile:
                canvas.paste(tile, (x * TILE_SIZE, y * TILE_SIZE))

    return canvas


def crop_forward_facing(panorama: Image.Image, heading: float) -> Image.Image:
    """Extracts a 1:1 forward-facing view (90° FOV) centered around the heading."""
    w, h = panorama.size
    heading = heading % 360.0

    center_x = int((heading / 360.0) * w)
    crop_size = h // 2
    half_crop = crop_size // 2

    tripled = Image.new("RGB", (w * 3, h))
    tripled.paste(panorama, (0, 0))
    tripled.paste(panorama, (w, 0))
    tripled.paste(panorama, (2 * w, 0))

    shifted_center_x = w + center_x
    left = shifted_center_x - half_crop
    top = (h - crop_size) // 2
    right = left + crop_size
    bottom = top + crop_size

    return tripled.crop((left, top, right, bottom))


def process_pano(item: dict):
    """Processes a single panorama item: fetches metadata, image, and saves pair."""
    pano_id = item.get("panoId")
    heading = item.get("heading", 0.0)

    if not pano_id:
        return False

    print(f"\n[+] Processing Pano ID: {pano_id}")

    lat = item.get("lat")
    lng = item.get("lng")
    country_code = None

    try:
        pano_meta = streetview.find_panorama_by_id(pano_id)
        if pano_meta:
            lat = pano_meta.lat or lat
            lng = pano_meta.lon or lng
            country_code = pano_meta.country_code
    except Exception as e:
        print(f"  └─ Metadata retrieval warning: {e}")

    panorama = download_and_stitch(pano_id, ZOOM)
    forward_image = crop_forward_facing(panorama, heading)

    image_filename = f"{pano_id}.jpg"
    meta_filename = f"{pano_id}.json"

    image_path = OUTPUT_DIR / image_filename
    meta_path = OUTPUT_DIR / meta_filename

    forward_image.save(image_path, "JPEG", quality=95)

    metadata = {
        "pano_id": pano_id,
        "latitude": lat,
        "longitude": lng,
        "country_code": country_code,
        "heading": heading,
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print(f"  Saved Image: {image_path.name}")
    print(f"  Saved Metadata: {meta_path.name} (Country: {country_code})")
    return True


def main():
    if not os.path.exists(JSON_INPUT_FILE):
        print(f"Error: Input file '{JSON_INPUT_FILE}' not found.")
        return

    with open(JSON_INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_panos = data.get("customCoordinates", [])
    panos = all_panos[START_ITEM - 1 :]
    total_available = len(panos)
    effective_limit = min(total_available, MAX_LIMIT)

    print(
        f"Found {len(all_panos)} panoramas. Starting from item {START_ITEM}; "
        f"{total_available} items are available. Maximum allowed limit is {MAX_LIMIT}."
    )

    try:
        requested_count = int(
            input(f"Enter amount of pairs to process (1-{effective_limit}): ")
        )
    except ValueError:
        print("Invalid number entered.")
        return

    # Cap input between 1 and effective_limit
    requested_count = max(1, min(requested_count, effective_limit))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    processed = 0
    for i in range(requested_count):
        print(
            f"\n--- Item {START_ITEM + i} "
            f"(batch item {i + 1} of {requested_count}) ---"
        )
        if process_pano(panos[i]):
            processed += 1

    print(f"\nDone! Successfully saved {processed} pair(s) in '{OUTPUT_DIR}'.")


if __name__ == "__main__":
    main()