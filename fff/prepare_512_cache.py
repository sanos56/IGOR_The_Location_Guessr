import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parent
TARGET_SIZE = 512


def cache_image(source_path: str, cache_path: Path) -> str:
    try:
        if cache_path.exists():
            with Image.open(cache_path) as image:
                image.verify()
                if image.size == (TARGET_SIZE, TARGET_SIZE):
                    return "cached"

        with Image.open(source_path) as image:
            resized = image.convert("RGB").resize(
                (TARGET_SIZE, TARGET_SIZE),
                Image.Resampling.LANCZOS,
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            resized.save(cache_path, "JPEG", quality=95, optimize=True)
        return "created"
    except Exception as error:
        return f"error: {source_path}: {error}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a 512x512 image cache for dataset_V2."
    )
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "dataset_V2_image_s2_level6.csv"),
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "dataset_V2_image_s2_level6_512.csv"),
    )
    parser.add_argument(
        "--cache-dir",
        default=str(ROOT / "dataset_V2_512"),
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    if "image_path" not in manifest.columns:
        raise RuntimeError("Manifest does not contain image_path")

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_paths = manifest["image_path"].drop_duplicates().tolist()
    jobs = [
        (source_path, cache_dir / f"{Path(source_path).stem}.jpg")
        for source_path in source_paths
    ]
    source_to_cache = {
        source_path: str(cache_path)
        for source_path, cache_path in jobs
    }

    status_counts = {"created": 0, "cached": 0, "error": 0}
    errors = []
    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(cache_image, source_path, cache_path): source_path
            for source_path, cache_path in jobs
        }
        for future in as_completed(futures):
            status = future.result()
            if status.startswith("error"):
                status_counts["error"] += 1
                errors.append(status)
            else:
                status_counts[status] += 1
            completed += 1
            if completed == 1 or completed % 5000 == 0 or completed == len(jobs):
                print(
                    f"Cached {completed}/{len(jobs)} images",
                    flush=True,
                )

    if errors:
        raise RuntimeError(
            f"{len(errors)} images failed; first error: {errors[0]}"
        )

    cached_manifest = manifest.copy()
    cached_manifest["source_image_path"] = cached_manifest["image_path"]
    cached_manifest["image_path"] = cached_manifest["image_path"].map(
        source_to_cache
    )
    cached_manifest["image_size"] = TARGET_SIZE

    output_path = Path(args.output)
    cached_manifest.to_csv(output_path, index=False)
    summary = {
        "source_manifest": str(args.manifest),
        "output_manifest": str(output_path),
        "cache_dir": str(cache_dir),
        "target_size": TARGET_SIZE,
        "unique_source_images": len(source_paths),
        "manifest_rows": len(cached_manifest),
        "status_counts": status_counts,
    }
    summary_path = output_path.with_suffix(".summary.json")
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved: {output_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
