from pathlib import Path
from PIL import Image

# Define input and output directories
input_dir = Path("F:/fff/panorama_output/crops")
output_dir = Path("F:/fff/panorama_output/center_crops")
output_dir.mkdir(parents=True, exist_ok=True)


# List of target files
image_files = [
    "crop_000_x0.jpg",
    "crop_001_x1024.jpg",
    "crop_002_x2048.jpg",
    "crop_003_x3072.jpg",
]

# Defining the 1024x1024 center crop box for a 2048x2048 image
# Format: (left, upper, right, lower)
crop_box = (512, 512, 1536, 1536)

for filename in image_files:
    img_path = input_dir / filename
    if img_path.exists():
        with Image.open(img_path) as img:
            # Perform the center crop
            cropped_img = img.crop(crop_box)

            # Save to the new directory
            save_path = output_dir / filename
            cropped_img.save(save_path, quality=95)
            print(f"Saved center crop: {save_path}")
    else:
        print(f"File not found: {img_path}")