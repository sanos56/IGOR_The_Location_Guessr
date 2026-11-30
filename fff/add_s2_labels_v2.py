import json
from pathlib import Path

import pandas as pd
from s2sphere import CellId, LatLng


ROOT = Path(__file__).resolve().parent
S2_LEVEL = 8


def make_s2_label(latitude: float, longitude: float) -> tuple[str, int]:
    latlng = LatLng.from_degrees(latitude, longitude)
    cell = CellId.from_lat_lng(latlng).parent(S2_LEVEL)
    return cell.to_token(), cell.id()


def main() -> None:
    location_input = ROOT / "dataset_V2_locations_splits.csv"
    location_output = ROOT / "dataset_V2_locations_s2_level8.csv"
    image_output = ROOT / "dataset_V2_image_s2_level8.csv"
    summary_output = ROOT / "dataset_V2_s2_level8_summary.json"

    locations = pd.read_csv(location_input)
    labels = locations.apply(
        lambda row: make_s2_label(row["latitude"], row["longitude"]),
        axis=1,
    )
    locations["s2_level8_token"] = labels.map(lambda label: label[0])
    locations["s2_level8_id"] = labels.map(lambda label: label[1])

    train_tokens = set(
        locations.loc[locations["split"] == "train", "s2_level8_token"]
    )
    token_to_class = {
        token: class_id
        for class_id, token in enumerate(sorted(train_tokens))
    }
    locations["s2_level8_class_id"] = locations["s2_level8_token"].map(
        token_to_class
    ).fillna(-1).astype(int)

    split_summary = {}
    for split_name in ("train", "validation", "test"):
        subset = locations.loc[locations["split"] == split_name]
        known = subset["s2_level8_token"].isin(train_tokens)
        split_summary[split_name] = {
            "locations": len(subset),
            "unique_s2_cells": subset["s2_level8_token"].nunique(),
            "known_training_cells": int(known.sum()),
            "unknown_training_cells": int((~known).sum()),
            "unknown_training_cell_ratio": float((~known).mean()),
            "unique_unknown_training_cells": int(
                subset.loc[~known, "s2_level8_token"].nunique()
            ),
        }

    train_support = (
        locations.loc[locations["split"] == "train"]
        .groupby("s2_level8_token")
        .size()
    )
    split_summary["training_support"] = {
        "classes": int(train_support.size),
        "median_locations_per_class": float(train_support.median()),
        "mean_locations_per_class": float(train_support.mean()),
        "singleton_classes": int((train_support == 1).sum()),
        "singleton_class_ratio": float((train_support == 1).mean()),
        "maximum_locations_per_class": int(train_support.max()),
    }

    locations.to_csv(location_output, index=False)

    images = pd.read_csv(ROOT / "dataset_V2_image_splits.csv")
    image_labels = images.merge(
        locations[
            [
                "pano_id",
                "s2_level8_token",
                "s2_level8_id",
                "s2_level8_class_id",
            ]
        ],
        on="pano_id",
        validate="many_to_one",
    )
    image_labels.to_csv(image_output, index=False)

    summary = {
        "s2_level": S2_LEVEL,
        "location_source": str(location_input),
        "location_output": str(location_output),
        "image_output": str(image_output),
        "total_locations": len(locations),
        "total_images": len(image_labels),
        "train_cell_count": len(train_tokens),
        "splits": split_summary,
    }
    with summary_output.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved: {location_output}")
    print(f"Saved: {image_output}")
    print(f"Saved: {summary_output}")


if __name__ == "__main__":
    main()
