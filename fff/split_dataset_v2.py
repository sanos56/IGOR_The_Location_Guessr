import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans


ROOT = Path(__file__).resolve().parent
PAIRS_DIR = ROOT / "dataset_V2"
SEED = 42
N_CLUSTERS = 600
TARGET_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}
TARGET_SIZE = (512, 512)


def load_locations() -> pd.DataFrame:
    records = []

    for metadata_path in PAIRS_DIR.glob("*.json"):
        try:
            with metadata_path.open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        except json.JSONDecodeError:
            continue

        pano_id = metadata.get("pano_id")
        if not pano_id or pano_id != metadata_path.stem:
            continue

        latitude = metadata.get("latitude")
        longitude = metadata.get("longitude")
        if not isinstance(latitude, (int, float)):
            continue
        if not isinstance(longitude, (int, float)):
            continue
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            continue

        image_names = metadata.get("image_names")
        if not isinstance(image_names, list) or len(image_names) != 4:
            image_names = [f"{pano_id}{view}.jpg" for view in range(1, 5)]

        view_paths = [PAIRS_DIR / image_name for image_name in image_names]
        if not all(image_path.exists() for image_path in view_paths):
            continue

        valid = True
        for image_path in view_paths:
            try:
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image:
                    if image.size != TARGET_SIZE:
                        valid = False
                        break
            except Exception:
                valid = False
                break
        if not valid:
            continue

        records.append(
            {
                "pano_id": pano_id,
                "latitude": latitude,
                "longitude": longitude,
                "country_code": metadata.get("country_code"),
                "heading": metadata.get("heading"),
                "view_count": 4,
                "view_1": str(view_paths[0]),
                "view_2": str(view_paths[1]),
                "view_3": str(view_paths[2]),
                "view_4": str(view_paths[3]),
                "metadata_path": str(metadata_path),
            }
        )

    locations = pd.DataFrame(records)
    if locations.empty:
        raise RuntimeError(f"No valid panorama sets found in {PAIRS_DIR}")
    if len(locations) != locations["pano_id"].nunique():
        raise RuntimeError("Duplicate pano_id values found")

    return locations


def assign_spatial_splits(locations: pd.DataFrame) -> pd.DataFrame:
    rng = random.Random(SEED)
    locations["spatial_cluster"] = -1
    locations["split"] = ""
    global_cluster_id = 0

    country_values = sorted(
        locations["country_code"].fillna("__UNKNOWN__").unique()
    )

    for country in country_values:
        country_mask = (
            locations["country_code"].fillna("__UNKNOWN__") == country
        )
        country_indices = locations.index[country_mask]
        country_locations = locations.loc[country_indices]
        country_total = len(country_locations)

        if country_total >= 90:
            local_cluster_count = max(
                3,
                round(country_total / 30),
            )
        else:
            local_cluster_count = min(country_total, 3)
        local_cluster_count = min(local_cluster_count, country_total)

        coordinates = country_locations[["latitude", "longitude"]].to_numpy()
        if local_cluster_count == 1:
            local_cluster_labels = [0] * country_total
        else:
            kmeans = KMeans(
                n_clusters=local_cluster_count,
                random_state=SEED,
                n_init=20,
            )
            local_cluster_labels = kmeans.fit_predict(coordinates)

        local_clusters = {}
        for row_index, local_label in zip(
            country_indices,
            local_cluster_labels,
        ):
            local_clusters.setdefault(int(local_label), []).append(row_index)

        cluster_items = list(local_clusters.items())
        rng.shuffle(cluster_items)
        cluster_items.sort(
            key=lambda item: len(item[1]),
            reverse=True,
        )

        target_sizes = {
            split_name: country_total * ratio
            for split_name, ratio in TARGET_RATIOS.items()
        }
        split_counts = {split_name: 0 for split_name in TARGET_RATIOS}

        for _, row_indices in cluster_items:
            cluster_size = len(row_indices)
            remaining = {
                split_name: target_sizes[split_name] - split_counts[split_name]
                for split_name in TARGET_RATIOS
            }
            selected_split = max(
                remaining,
                key=lambda split_name: remaining[split_name],
            )
            split_counts[selected_split] += cluster_size

            for row_index in row_indices:
                locations.at[row_index, "spatial_cluster"] = global_cluster_id
                locations.at[row_index, "split"] = selected_split

            global_cluster_id += 1

    split_cluster_sets = {
        split_name: set(
            locations.loc[
                locations["split"] == split_name,
                "spatial_cluster",
            ]
        )
        for split_name in TARGET_RATIOS
    }
    for first_name in TARGET_RATIOS:
        for second_name in TARGET_RATIOS:
            if first_name >= second_name:
                continue
            overlap = split_cluster_sets[first_name] & split_cluster_sets[second_name]
            if overlap:
                raise RuntimeError(
                    f"Spatial cluster overlap: {first_name} and {second_name}"
                )

    return locations


def expand_image_manifest(locations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, location in locations.iterrows():
        for view_number in range(1, 5):
            rows.append(
                {
                    "pano_id": location["pano_id"],
                    "latitude": location["latitude"],
                    "longitude": location["longitude"],
                    "country_code": location["country_code"],
                    "heading": location["heading"],
                    "spatial_cluster": location["spatial_cluster"],
                    "split": location["split"],
                    "view": view_number,
                    "image_path": location[f"view_{view_number}"],
                    "metadata_path": location["metadata_path"],
                }
            )

    return pd.DataFrame(rows)


def summarize(
    locations: pd.DataFrame,
    images: pd.DataFrame,
) -> dict:
    summary = {
        "seed": SEED,
        "n_spatial_clusters": int(locations["spatial_cluster"].nunique()),
        "target_ratios": TARGET_RATIOS,
        "total_locations": len(locations),
        "total_images": len(images),
        "splits": {},
    }

    for split_name in TARGET_RATIOS:
        location_subset = locations.loc[locations["split"] == split_name]
        image_subset = images.loc[images["split"] == split_name]
        summary["splits"][split_name] = {
            "locations": len(location_subset),
            "location_ratio": len(location_subset) / len(locations),
            "images": len(image_subset),
            "spatial_clusters": location_subset["spatial_cluster"].nunique(),
            "country_counts": (
                location_subset["country_code"]
                .fillna("__UNKNOWN__")
                .value_counts()
                .sort_index()
                .to_dict()
            ),
        }

    return summary


def main() -> None:
    locations = load_locations()
    locations = assign_spatial_splits(locations)
    images = expand_image_manifest(locations)

    locations.to_csv(ROOT / "dataset_V2_locations_splits.csv", index=False)
    images.to_csv(ROOT / "dataset_V2_image_splits.csv", index=False)

    summary = summarize(locations, images)
    summary_path = ROOT / "dataset_V2_split_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved: {ROOT / 'dataset_V2_locations_splits.csv'}")
    print(f"Saved: {ROOT / 'dataset_V2_image_splits.csv'}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
