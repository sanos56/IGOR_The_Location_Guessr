import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans


ROOT = Path(__file__).resolve().parent
PAIRS_DIR = ROOT / "output_pairs"
SEED = 42
N_CLUSTERS = 200
TARGET_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def haversine_km(first: np.ndarray, second: np.ndarray) -> float:
    lat1, lon1 = np.radians(first)
    lat2, lon2 = np.radians(second)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def load_records() -> pd.DataFrame:
    records = []
    for json_path in PAIRS_DIR.glob("*.json"):
        image_path = json_path.with_suffix(".jpg")
        if not image_path.exists():
            continue

        with json_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)

        records.append(
            {
                "pano_id": metadata["pano_id"],
                "image_path": str(image_path),
                "latitude": metadata["latitude"],
                "longitude": metadata["longitude"],
                "country_code": metadata.get("country_code"),
                "heading": metadata.get("heading"),
            }
        )

    dataframe = pd.DataFrame(records)
    if dataframe.empty:
        raise RuntimeError(f"No image/JSON pairs found in {PAIRS_DIR}")

    if len(dataframe) != len(dataframe["pano_id"].unique()):
        raise RuntimeError("Duplicate pano_id values found")

    valid_coordinates = (
        dataframe["latitude"].between(-90.0, 90.0)
        & dataframe["longitude"].between(-180.0, 180.0)
    )
    if not valid_coordinates.all():
        raise RuntimeError("Invalid latitude or longitude values found")

    valid_images = []
    for image_path in dataframe["image_path"]:
        try:
            with Image.open(image_path) as image:
                image.verify()
            valid_images.append(True)
        except Exception:
            valid_images.append(False)
    if not all(valid_images):
        raise RuntimeError("One or more JPEG files are invalid")

    return dataframe


def assign_clusters(dataframe: pd.DataFrame) -> pd.DataFrame:
    coordinates = dataframe[["latitude", "longitude"]].to_numpy()
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=SEED, n_init=20)
    dataframe["spatial_cluster"] = kmeans.fit_predict(coordinates)

    cluster_sizes = dataframe.groupby("spatial_cluster").size().to_dict()
    total = len(dataframe)
    target_sizes = {
        split_name: total * ratio
        for split_name, ratio in TARGET_RATIOS.items()
    }

    rng = random.Random(SEED)
    cluster_ids = list(cluster_sizes)
    rng.shuffle(cluster_ids)
    cluster_ids.sort(
        key=lambda cluster_id: cluster_sizes[cluster_id],
        reverse=True,
    )

    split_counts = {split_name: 0 for split_name in TARGET_RATIOS}
    assignment = {}
    for cluster_id in cluster_ids:
        remaining_counts = {
            split_name: target_sizes[split_name] - split_counts[split_name]
            for split_name in TARGET_RATIOS
        }
        selected_split = max(
            remaining_counts,
            key=lambda split_name: remaining_counts[split_name],
        )
        assignment[cluster_id] = selected_split
        split_counts[selected_split] += cluster_sizes[cluster_id]

    dataframe["split"] = dataframe["spatial_cluster"].map(assignment)

    # Apply a final exact non-overlap invariant check.
    for split_name in TARGET_RATIOS:
        clusters = set(dataframe.loc[dataframe["split"] == split_name, "spatial_cluster"])
        for other_name in TARGET_RATIOS:
            if split_name == other_name:
                continue
            if clusters & set(
                dataframe.loc[dataframe["split"] == other_name, "spatial_cluster"]
            ):
                raise RuntimeError("Spatial cluster overlaps between dataset splits")

    return dataframe


def summarize(dataframe: pd.DataFrame) -> dict:
    summary = {
        "seed": SEED,
        "n_clusters": N_CLUSTERS,
        "target_ratios": TARGET_RATIOS,
        "total_samples": len(dataframe),
        "splits": {},
    }

    for split_name in TARGET_RATIOS:
        subset = dataframe.loc[dataframe["split"] == split_name]
        summary["splits"][split_name] = {
            "samples": len(subset),
            "ratio": len(subset) / len(dataframe),
            "spatial_clusters": subset["spatial_cluster"].nunique(),
            "country_counts": (
                subset["country_code"]
                .fillna("__UNKNOWN__")
                .value_counts()
                .sort_index()
                .to_dict()
            ),
        }

    summary["max_centroid_distance_km"] = {}
    for split_name in TARGET_RATIOS:
        for other_name in TARGET_RATIOS:
            if split_name >= other_name:
                continue
            first = dataframe.loc[
                dataframe["split"] == split_name,
                ["latitude", "longitude"],
            ].mean(axis=0).to_numpy()
            second = dataframe.loc[
                dataframe["split"] == other_name,
                ["latitude", "longitude"],
            ].mean(axis=0).to_numpy()
            summary["max_centroid_distance_km"][f"{split_name}-{other_name}"] = (
                haversine_km(first, second)
            )

    return summary


def main() -> None:
    dataframe = load_records()
    dataframe = assign_clusters(dataframe)

    dataframe.to_csv(ROOT / "dataset_splits.csv", index=False)

    summary = summarize(dataframe)
    with (ROOT / "dataset_split_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved: {ROOT / 'dataset_splits.csv'}")
    print(f"Saved: {ROOT / 'dataset_split_summary.json'}")


if __name__ == "__main__":
    main()
