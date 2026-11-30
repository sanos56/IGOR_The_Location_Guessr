import json
from pathlib import Path

import pandas as pd
from s2sphere import CellId, LatLng


ROOT = Path(__file__).resolve().parent
S2_LEVEL = 12


def level_12_label(latitude: float, longitude: float) -> tuple[str, int]:
    latlng = LatLng.from_degrees(latitude, longitude)
    cell_id = CellId.from_lat_lng(latlng).parent(S2_LEVEL)
    return cell_id.to_token(), cell_id.id()


def main() -> None:
    input_path = ROOT / "dataset_splits.csv"
    output_path = ROOT / "dataset_s2_level12.csv"
    summary_path = ROOT / "dataset_s2_level12_summary.json"

    dataframe = pd.read_csv(input_path)
    labels = dataframe.apply(
        lambda row: level_12_label(row["latitude"], row["longitude"]),
        axis=1,
    )
    dataframe["s2_level12_token"] = labels.map(lambda label: label[0])
    dataframe["s2_level12_id"] = labels.map(lambda label: label[1])

    train_tokens = set(
        dataframe.loc[dataframe["split"] == "train", "s2_level12_token"]
    )
    token_to_class = {
        token: class_id
        for class_id, token in enumerate(sorted(train_tokens))
    }
    dataframe["s2_level12_class_id"] = dataframe["s2_level12_token"].map(
        token_to_class
    )

    split_summary = {}
    for split_name in ("train", "validation", "test"):
        subset = dataframe.loc[dataframe["split"] == split_name]
        known = subset["s2_level12_token"].isin(train_tokens)
        split_summary[split_name] = {
            "samples": len(subset),
            "unique_s2_cells": subset["s2_level12_token"].nunique(),
            "known_training_cells": int(known.sum()),
            "unknown_training_cells": int((~known).sum()),
            "unknown_training_cell_ratio": float((~known).mean()),
            "unique_unknown_training_cells": int(
                subset.loc[~known, "s2_level12_token"].nunique()
            ),
        }

    summary = {
        "s2_level": S2_LEVEL,
        "source": str(input_path),
        "output": str(output_path),
        "train_cell_count": len(train_tokens),
        "total_samples": len(dataframe),
        "splits": split_summary,
    }

    dataframe.to_csv(output_path, index=False)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved: {output_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
