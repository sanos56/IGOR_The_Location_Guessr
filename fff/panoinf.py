import os
import json
from io import BytesIO
from pathlib import Path
from typing import Optional, Dict, Any

import requests
from PIL import Image

# --- Configuration ---
ZOOM = 3  # Zoom level
TILE_SIZE = 512
CROP_SIZE = 2048  # Resulting stitched image crop size
CENTER_CROP_SIZE = 1024  # Final center crop output
OUTPUT_DIR = Path("./panorama_output")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": "https://www.google.com/maps/",
}


def fetch_metadata(pano_id: str) -> Optional[Dict[str, Any]]:
    """
    Fetch panorama metadata (lat, long, country code) with minimal API requests.
    Uses Google Maps Street View metadata endpoint.
    """
    try:
        url = f"https://maps.googleapis.com/maps/api/js/ViewportInfoService.GetViewportInfo?1m1=[{pano_id}]"
        
        response = requests.get(url, headers=HEADERS, timeout=10)
        
        if response.status_code == 200:
            # Try alternative: Direct Street View metadata via image fetch with metadata
            # This extracts EXIF-like data from the panorama endpoint
            metadata = {
                "pano_id": pano_id,
                "lat": None,
                "lon": None,
                "country_code": None,
            }
            
            # Attempt to get metadata from Street View Image metadata endpoint
            meta_url = f"https://streetviewpixels-pa.googleapis.com/v1/metadata?panoid={pano_id}"
            meta_response = requests.get(meta_url, headers=HEADERS, timeout=10)
            
            if meta_response.status_code == 200:
                try:
                    meta_data = meta_response.json()
                    metadata["lat"] = meta_data.get("Location", {}).get("Lat")
                    metadata["lon"] = meta_data.get("Location", {}).get("Lng")
                    metadata["country_code"] = meta_data.get("CountryCode")
                except:
                    pass
            
            return metadata
        
    except Exception as e:
        print(f"Error fetching metadata: {e}")
    
    return None


def fetch_tile(pano_id: str, zoom: int, x: int, y: int) -> Optional[Image.Image]:
    """Fetch a single panorama tile."""
    url = f"https://streetviewpixels-pa.googleapis.com/v1/tile?cb_client=maps_sv.tactile&panoid={pano_id}&x={x}&y={y}&zoom={zoom}"
    
    try:
        res = requests.get(url, headers=HEADERS, timeout=10)
        
        if res.status_code == 200 and len(res.content) > 0:
            return Image.open(BytesIO(res.content)).convert("RGB")
        else:
            print(f"  Tile ({x}, {y}) failed: HTTP {res.status_code}")
    
    except Exception as e:
        print(f"  Error fetching tile ({x}, {y}): {e}")
    
    return None


def download_and_stitch(pano_id: str, zoom: int) -> Image.Image:
    """Download tiles and stitch into single panorama image."""
    cols = 2 ** zoom
    rows = 2 ** (zoom - 1)
    
    canvas = Image.new("RGB", (cols * TILE_SIZE, rows * TILE_SIZE))
    print(f"Downloading tiles ({cols}×{rows} grid)...")
    
    tile_count = 0
    for y in range(rows):
        for x in range(cols):
            tile = fetch_tile(pano_id, zoom, x, y)
            if tile:
                canvas.paste(tile, (x * TILE_SIZE, y * TILE_SIZE))
                tile_count += 1
            else:
                print(f"  Missing tile at ({x}, {y})")
    
    print(f"Downloaded {tile_count}/{cols * rows} tiles")
    return canvas


def extract_center_crop(panorama: Image.Image) -> Image.Image:
    """Extract center 1024x1024 crop from panorama."""
    w, h = panorama.size
    
    # Calculate center crop box for 1024x1024 from larger image
    left = (w - CENTER_CROP_SIZE) // 2
    top = (h - CENTER_CROP_SIZE) // 2
    right = left + CENTER_CROP_SIZE
    bottom = top + CENTER_CROP_SIZE
    
    center_crop = panorama.crop((left, top, right, bottom))
    return center_crop


def process_panorama(pano_id: str) -> bool:
    """
    Main function: Download panorama, extract center crop, and save metadata.
    Returns True if successful, False otherwise.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Processing Panorama ID: {pano_id}")
    print(f"{'='*60}\n")
    
    # Step 1: Fetch metadata
    print("Step 1: Fetching metadata...")
    metadata = fetch_metadata(pano_id)
    
    if not metadata:
        print("  ⚠ Could not fetch metadata, continuing with pano_id only")
        metadata = {"pano_id": pano_id, "lat": None, "lon": None, "country_code": None}
    else:
        print(f"  ✓ Pano ID: {metadata['pano_id']}")
        if metadata['lat']:
            print(f"  ✓ Coordinates: {metadata['lat']}, {metadata['lon']}")
        if metadata['country_code']:
            print(f"  ✓ Country Code: {metadata['country_code']}")
    
    # Step 2: Download and stitch panorama
    print("\nStep 2: Downloading and stitching panorama...")
    try:
        panorama = download_and_stitch(pano_id, ZOOM)
        print(f"  ✓ Panorama stitched: {panorama.size}")
    except Exception as e:
        print(f"  ✗ Failed to download panorama: {e}")
        return False
    
    # Step 3: Extract center crop
    print("\nStep 3: Extracting center crop...")
    center_crop = extract_center_crop(panorama)
    crop_path = OUTPUT_DIR / "crop_001_x1024.jpg"
    center_crop.save(crop_path, "JPEG", quality=95)
    print(f"  ✓ Saved: {crop_path.name}")
    
    # Step 4: Save metadata as JSON
    print("\nStep 4: Saving metadata...")
    metadata_path = OUTPUT_DIR / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  ✓ Saved: {metadata_path.name}")
    
    print(f"\n{'='*60}")
    print("✓ Processing complete!")
    print(f"{'='*60}")
    print(f"\nOutput files:")
    print(f"  • {crop_path}")
    print(f"  • {metadata_path}\n")
    
    return True


if __name__ == "__main__":
    # Example usage - can be run from command line or imported
    import sys
    
    if len(sys.argv) > 1:
        pano_id = sys.argv[1]
    else:
        # Default example
        pano_id = "BbaNxOP8p1S_jZuqk_0rvA"
    
    success = process_panorama(pano_id)
    sys.exit(0 if success else 1)