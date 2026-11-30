import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from streetlevel import streetview

# --- Configuration ---
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_FILE = SCRIPT_DIR / "Vali-Europe-75k-locations.json"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "dataset_V3"
OUTPUT_DIR = DEFAULT_OUTPUT_DIR
MAX_LIMIT = 100000  # Maximum allowed limit per execution run
ZOOM = 3  # Zoom level (8x4 grid of 512px tiles)
TILE_SIZE = 512
VIEW_COUNT = 4
VIEW_OFFSETS = (0.0, 90.0, 180.0, 270.0)
SAVE_SIZE = 512
MAX_TILE_WORKERS = 8
DEFAULT_PANORAMA_WORKERS = 3
MAX_TILE_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 1.0

# Black-artefact detection thresholds
BLACK_PIXEL_LUMA_MAX = 8       # Pixel channel/luma threshold considered "black"
MAX_TILE_BLACK_RATIO = 0.98    # Reject a 512x512 tile if >=98% is near-black
MAX_VIEW_BLACK_RATIO = 0.20    # Reject a view if >=20% total pixels are near-black
MAX_STRIPE_BLACK_RATIO = 0.85  # Reject a view if any row/col strip is >=85% black

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": "https://www.google.com/maps/",
}


def is_mostly_black_tile(image: Image.Image) -> bool:
    """Return True if a tile is solid/mostly black (missing data returned as 200)."""
    arr = np.asarray(image, dtype=np.uint8)
    black_mask = np.max(arr, axis=2) <= BLACK_PIXEL_LUMA_MAX
    return float(np.mean(black_mask)) >= MAX_TILE_BLACK_RATIO


def has_black_bar(image: Image.Image) -> bool:
    """Return True if a cropped view contains a black bar/strip or excessive black."""
    arr = np.asarray(image, dtype=np.uint8)
    black_mask = np.max(arr, axis=2) <= BLACK_PIXEL_LUMA_MAX

    if float(np.mean(black_mask)) >= MAX_VIEW_BLACK_RATIO:
        return True

    col_black_ratio = np.mean(black_mask, axis=0)
    row_black_ratio = np.mean(black_mask, axis=1)

    if np.any(col_black_ratio >= MAX_STRIPE_BLACK_RATIO) or np.any(
        row_black_ratio >= MAX_STRIPE_BLACK_RATIO
    ):
        return True

    return False


def fetch_tile(pano_id: str, zoom: int, x: int, y: int) -> Image.Image | None:
    """Fetch a single tile from Google Street View."""
    url = f"https://streetviewpixels-pa.googleapis.com/v1/tile?cb_client=maps_sv.tactile&panoid={pano_id}&x={x}&y={y}&zoom={zoom}"
    for attempt in range(1, MAX_TILE_ATTEMPTS + 1):
        try:
            res = requests.get(url, headers=HEADERS, timeout=10)
            if res.status_code == 200 and len(res.content) > 0:
                tile = Image.open(BytesIO(res.content)).convert("RGB")
                if tile.size != (TILE_SIZE, TILE_SIZE):
                    raise ValueError(
                        f"Unexpected tile size {tile.size}, expected {(TILE_SIZE, TILE_SIZE)}"
                    )
                if is_mostly_black_tile(tile):
                    print(f"  Tile ({x}, {y}) is mostly black; not retrying")
                    return None
                return tile
            print(
                f"  Tile ({x}, {y}) attempt {attempt}/{MAX_TILE_ATTEMPTS}: "
                f"HTTP {res.status_code}"
            )
        except (requests.RequestException, OSError, ValueError) as error:
            print(
                f"  Tile ({x}, {y}) attempt {attempt}/{MAX_TILE_ATTEMPTS}: "
                f"{error}"
            )

        if attempt < MAX_TILE_ATTEMPTS:
            time.sleep(RETRY_DELAY_SECONDS)
    return None


def download_and_stitch(pano_id: str, zoom: int) -> Image.Image:
    """Download grid tiles and stitch into a full equirectangular image."""
    cols = 2**zoom
    rows = 2 ** (zoom - 1)
    canvas = Image.new("RGB", (cols * TILE_SIZE, rows * TILE_SIZE))

    jobs = [
        (x, y)
        for y in range(rows)
        for x in range(cols)
    ]
    with ThreadPoolExecutor(max_workers=MAX_TILE_WORKERS) as executor:
        futures = {
            executor.submit(fetch_tile, pano_id, zoom, x, y): (x, y)
            for x, y in jobs
        }
        for future in as_completed(futures):
            x, y = futures[future]
            tile = future.result()
            if tile is None:
                for pending in futures:
                    if pending is not future:
                        pending.cancel()
                raise RuntimeError(
                    f"Panorama tile ({x}, {y}) failed; canceled pending tile requests"
                )
            canvas.paste(tile, (x * TILE_SIZE, y * TILE_SIZE))

    return canvas


def crop_view(panorama: Image.Image, heading: float) -> Image.Image:
    """Extract a square 90-degree field-of-view crop at the requested heading."""
    w, h = panorama.size
    if w == 0 or h == 0:
        raise ValueError("Panorama has invalid dimensions")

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


def crop_four_views(panorama: Image.Image, heading: float) -> list[Image.Image]:
    """Extract four 90-degree views covering 360 degrees around the heading."""
    return [
        crop_view(panorama, heading + offset)
        for offset in VIEW_OFFSETS
    ]


def has_complete_output(pano_id: str) -> bool:
    """Return True only when metadata and all four valid views exist."""
    meta_path = OUTPUT_DIR / f"{pano_id}.json"
    if not meta_path.exists():
        return False

    for view_number in range(1, VIEW_COUNT + 1):
        image_path = OUTPUT_DIR / f"{pano_id}{view_number}.jpg"
        if not image_path.exists():
            return False
        try:
            with Image.open(image_path) as image:
                rgb = image.convert("RGB")
                if rgb.size != (SAVE_SIZE, SAVE_SIZE) or has_black_bar(rgb):
                    return False
        except Exception:
            return False

    return True


def process_pano(item: dict):
    """Processes a single panorama item and saves four views plus metadata."""
    pano_id = item.get("panoId")
    heading = item.get("heading", 0.0)

    if not pano_id:
        return False

    meta_path = OUTPUT_DIR / f"{pano_id}.json"
    if has_complete_output(pano_id):
        print(f"\n[=] Skipping completed panorama: {pano_id}")
        return True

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
        print(f"  Metadata retrieval warning: {e}")

    try:
        panorama = download_and_stitch(pano_id, ZOOM)
    except RuntimeError as error:
        print(f"  Panorama download failed: {error}")
        return False

    four_views = crop_four_views(panorama, heading)
    resized_views = [
        view_image.resize((SAVE_SIZE, SAVE_SIZE), Image.Resampling.LANCZOS)
        for view_image in four_views
    ]

    if any(has_black_bar(view) for view in resized_views):
        print("  Rejected panorama: black bar/strip detected in cropped view")
        return False

    image_names = []
    for view_number, view_image in enumerate(resized_views, start=1):
        image_filename = f"{pano_id}{view_number}.jpg"
        image_path = OUTPUT_DIR / image_filename
        view_image.save(image_path, "JPEG", quality=90)
        image_names.append(image_filename)

    metadata = {
        "pano_id": pano_id,
        "latitude": lat,
        "longitude": lng,
        "country_code": country_code or item.get("countryCode"),
        "heading": heading,
        "view_count": VIEW_COUNT,
        "view_offsets_degrees": list(VIEW_OFFSETS),
        "image_names": image_names,
        "location_tags": item.get("extra", {}),
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    for image_name in image_names:
        print(f"  Saved Image: {image_name}")
    print(f"  Saved Metadata: {meta_path.name} (Country: {country_code})")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Download and crop four Street View images per location."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_FILE),
        help="Vali-generated locations JSON or map-making customCoordinates JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for images and per-location metadata.",
    )
    parser.add_argument(
        "--start-item",
        type=int,
        default=1,
        help="1-based location index to start with.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Number of locations to process; prompts if omitted.",
    )
    parser.add_argument(
        "--panorama-workers",
        type=int,
        default=DEFAULT_PANORAMA_WORKERS,
        help=(
            "Number of locations to process concurrently "
            f"(default: {DEFAULT_PANORAMA_WORKERS})."
        ),
    )
    parser.add_argument(
        "--max-limit",
        type=int,
        default=MAX_LIMIT,
        help=f"Maximum locations per run (default: {MAX_LIMIT}).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if args.start_item < 1:
        raise ValueError("--start-item must be at least 1")
    if args.panorama_workers < 1:
        raise ValueError("--panorama-workers must be at least 1")
    if args.max_limit < 1:
        raise ValueError("--max-limit must be at least 1")

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        all_panos = data.get("customCoordinates", [])
    elif isinstance(data, list):
        all_panos = data
    else:
        raise ValueError(
            "Input JSON must be a Vali location array or contain "
            "a customCoordinates array."
        )

    if not isinstance(all_panos, list):
        raise ValueError("Input locations must be a JSON array.")
    if args.start_item > len(all_panos):
        raise ValueError(
            f"--start-item {args.start_item} exceeds the "
            f"{len(all_panos)} available locations."
        )

    panos = all_panos[args.start_item - 1 :]
    effective_limit = min(len(panos), args.max_limit)
    print(
        f"Found {len(all_panos)} locations. Starting at item "
        f"{args.start_item}; up to {effective_limit} can be processed "
        f"this run."
    )

    if args.count is None:
        try:
            requested_count = int(
                input(f"Enter amount of locations to process (1-{effective_limit}): ")
            )
        except ValueError as error:
            raise ValueError("Invalid location count entered.") from error
    else:
        requested_count = args.count

    if requested_count < 1 or requested_count > effective_limit:
        raise ValueError(
            f"--count must be between 1 and {effective_limit}."
        )

    global OUTPUT_DIR
    OUTPUT_DIR = Path(args.output_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    processed = 0
    selected_panos = panos[:requested_count]
    with ThreadPoolExecutor(max_workers=args.panorama_workers) as executor:
        futures = {
            executor.submit(process_pano, item): index
            for index, item in enumerate(selected_panos, start=args.start_item)
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            item_index = futures[future]
            print(
                f"\n--- Item {item_index} "
                f"(completed {completed} of {requested_count}) ---"
            )
            if future.result():
                processed += 1

    print(f"\nDone! Successfully saved {processed} pair(s) in '{OUTPUT_DIR}'.")


if __name__ == "__main__":
    main()