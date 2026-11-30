import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parent


def cache_image(source_path: str, cache_path: Path) -> tuple[str, str]:
    source = Path(source_path)
    try:
        if cache_path.exists():
            with Image.open(cache_path) as cached:
                cached.verify()
                if cached.size == (224, 224):
                    return "cached", source_path

        with Image.open(source) as image:
            image = image.convert("RGB")
            image = image.resize(
                (224, 224),
                Image.Resampling.LANCZOS,
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(cache_path, "JPEG", quality=90, optimize=True)
            return "created", source_path
    except Exception as error:
        return "error", f"{source_path}: {error}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a 224x224 JPEG cache and cached image manifest."
    )
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "dataset_V2_image_splits.csv"),
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "dataset_V2_image_splits_224.csv"),
    )
    parser.add_argument(
        "--cache-dir",
        default=str(ROOT / "dataset_V2_224"),
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    if "image_path" not in manifest.columns:
        raise RuntimeError("Manifest does not contain image_path")

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    source_paths = manifest["image_path"].drop_duplicates().tolist()
    jobs = []
    for source_path in source_paths:
        source = Path(source_path)
        cache_path = cache_dir / f"{source.stem}.jpg"
        jobs.append((source_path, cache_path))

    source_to_cache = {}
    status_counts = {"created": 0, "cached": 0, "error": 0}
    errors = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(cache_image, source_path, cache_path): source_path
            for source_path, cache_path in jobs
        }
        completed = 0
        for future in as_completed(futures):
            source_path = futures[future]
            status, detail = future.result()
            status_counts[status] += 1
            if status == "error":
                errors.append(detail)
                continue

            source = Path(source_path)
            source_to_cache[source_path] = str(cache_dir / f"{source.stem}.jpg")
            completed += 1
            if completed == 1 or completed % 5000 == 0 or completed == len(jobs):
                print(
                    f"Cached {completed}/{len(jobs)} images "
                    f"(created={status_counts['created']}, "
                    f"existing={status_counts['cached']})",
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
    cached_manifest["image_size"] = 224

    if cached_manifest["image_path"].isna().any():
        raise RuntimeError("One or more cached image paths are missing")

    output_path = Path(args.output)
    cached_manifest.to_csv(output_path, index=False)

    summary = {
        "source_manifest": str(Path(args.manifest)),
        "output_manifest": str(output_path),
        "cache_dir": str(cache_dir),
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
