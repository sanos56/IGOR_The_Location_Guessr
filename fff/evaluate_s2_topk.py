import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch_directml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from s2sphere import CellId


ROOT = Path(__file__).resolve().parent
NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)


class PredictionDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame) -> None:
        self.manifest = manifest.reset_index(drop=True)
        self.transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                NORMALIZE,
            ]
        )

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int):
        row = self.manifest.iloc[index]
        with Image.open(row["image_path"]) as image:
            pixels = self.transform(image.convert("RGB"))
        return pixels, str(row["pano_id"]), int(row["s2_level6_class_id"])


def haversine_km(
    latitude_a: np.ndarray,
    longitude_a: np.ndarray,
    latitude_b: np.ndarray,
    longitude_b: np.ndarray,
) -> np.ndarray:
    lat_a = np.radians(latitude_a)
    lon_a = np.radians(longitude_a)
    lat_b = np.radians(latitude_b)
    lon_b = np.radians(longitude_b)
    dlat = lat_b - lat_a
    dlon = lon_b - lon_a
    haversine = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat_a) * np.cos(lat_b) * np.sin(dlon / 2.0) ** 2
    )
    haversine = np.clip(haversine, 0.0, 1.0)
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(haversine))


def spherical_weighted_coordinate(
    coordinates: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    latitudes = np.radians(coordinates[:, 0])
    longitudes = np.radians(coordinates[:, 1])
    unit_vectors = np.column_stack(
        (
            np.cos(latitudes) * np.cos(longitudes),
            np.cos(latitudes) * np.sin(longitudes),
        )
    )
    unit_vectors = np.column_stack(
        (
            unit_vectors[:, 0],
            unit_vectors[:, 1],
            np.sin(latitudes),
        )
    )
    weights = np.asarray(weights, dtype=np.float64)
    weights /= max(weights.sum(), 1e-12)
    vector = np.average(unit_vectors, axis=0, weights=weights)
    norm = np.linalg.norm(vector)
    if norm == 0:
        return coordinates[0]
    vector /= norm
    latitude = float(np.degrees(np.arcsin(
        np.clip(vector[2], -1.0, 1.0)
    )))
    longitude = float(np.degrees(np.arctan2(
        vector[1],
        vector[0],
    )))
    return np.asarray([latitude, longitude], dtype=np.float64)


def spatial_metrics(
    true_coordinates: np.ndarray,
    predicted_coordinates: np.ndarray,
) -> dict:
    distances = haversine_km(
        true_coordinates[:, 0],
        true_coordinates[:, 1],
        predicted_coordinates[:, 0],
        predicted_coordinates[:, 1],
    )
    return {
        "mean_error_km": float(distances.mean()),
        "median_error_km": float(np.median(distances)),
        "accuracy_25km": float((distances <= 25).mean()),
        "accuracy_200km": float((distances <= 200).mean()),
        "accuracy_1000km": float((distances <= 1000).mean()),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pano_coordinates: dict[str, np.ndarray],
    class_coordinates: dict[int, np.ndarray],
    top_k_values: list[int],
) -> dict:
    model.eval()
    all_true_targets = []
    all_predictions = []
    top_lists = {}

    for pixels, pano_ids, targets in loader:
        pixels = pixels.to(device)
        probabilities = torch.softmax(model(pixels), dim=1)
        maximum_k = max(top_k_values)
        top_probabilities, top_classes = probabilities.topk(
            k=min(maximum_k, probabilities.shape[1]),
            dim=1,
        )
        top_lists.setdefault("probabilities", []).append(
            top_probabilities.detach().cpu().numpy()
        )
        top_lists.setdefault("classes", []).append(
            top_classes.detach().cpu().numpy()
        )
        all_predictions.append(
            top_classes[:, 0].detach().cpu().numpy()
        )
        all_true_targets.extend(targets.tolist())

    probabilities = np.concatenate(top_lists["probabilities"])
    class_ids = np.concatenate(top_lists["classes"])
    predictions = np.concatenate(all_predictions)
    true_targets = np.asarray(all_true_targets)

    known_mask = true_targets >= 0
    exact_known = float(
        np.mean(predictions[known_mask] == true_targets[known_mask])
    )
    exact_overall = float(np.mean(predictions == true_targets))

    pano_ids = [
        pano_id
        for pano_batch in loader
        for pano_id in []
    ]
    return {
        "exact_overall_accuracy": exact_overall,
        "exact_known_accuracy": exact_known,
        "known_locations": int(known_mask.sum()),
        "unknown_locations": int((~known_mask).sum()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep S2 top-K spatial decoding on an existing checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "baseline_runs" / "s2" / "epoch_10.pt"),
    )
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "dataset_V2_image_s2_level6_224.csv"),
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="test",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32],
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch_directml.device()

    manifest = pd.read_csv(args.manifest)
    manifest = manifest.loc[manifest["split"] == args.split].copy()
    dataset = PredictionDataset(manifest)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=False,
        persistent_workers=args.workers > 0,
    )

    location_manifest = pd.read_csv(
        ROOT / "dataset_V2_locations_s2_level6.csv"
    )
    pano_coordinates = {
        str(row.pano_id): np.asarray(
            [row.latitude, row.longitude],
            dtype=np.float64,
        )
        for row in location_manifest[
            ["pano_id", "latitude", "longitude"]
        ].drop_duplicates("pano_id").itertuples(index=False)
    }

    class_coordinates = {}
    train_locations = location_manifest.loc[
        location_manifest["split"] == "train"
    ]
    for row in train_locations[
        ["s2_level6_class_id", "s2_level6_token"]
    ].drop_duplicates().itertuples(index=False):
        class_id = int(row.s2_level6_class_id)
        if class_id < 0:
            continue
        center = CellId.from_token(row.s2_level6_token).to_lat_lng()
        class_coordinates[class_id] = np.asarray(
            [center.lat().degrees, center.lng().degrees],
            dtype=np.float64,
        )

    number_of_classes = max(class_coordinates) + 1
    model = models.resnet18(
        weights=models.ResNet18_Weights.IMAGENET1K_V1
    )
    model.fc = nn.Linear(model.fc.in_features, number_of_classes)
    state = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(state)
    model = model.to(device)

    manifest_panos = manifest[
        ["pano_id"]
    ].drop_duplicates()["pano_id"].tolist()

    # Run the checkpoint once and collect probabilities.
    model.eval()
    probability_rows = []
    class_rows = []
    target_rows = []
    pano_rows = []
    with torch.no_grad():
        for pixels, pano_ids, targets in loader:
            pixels = pixels.to(device)
            probabilities = torch.softmax(model(pixels), dim=1)
            maximum_k = max(args.top_k)
            top_probabilities, top_classes = probabilities.topk(
                k=min(maximum_k, probabilities.shape[1]),
                dim=1,
            )
            probability_rows.append(
                top_probabilities.detach().cpu().numpy()
            )
            class_rows.append(top_classes.detach().cpu().numpy())
            target_rows.extend(targets.tolist())
            pano_rows.extend(pano_ids)

    probabilities = np.concatenate(probability_rows)
    class_ids = np.concatenate(class_rows)
    true_targets = np.asarray(target_rows)
    predictions = class_ids[:, 0]

    true_coordinates = np.asarray([
        pano_coordinates[pano_id]
        for pano_id in pano_rows
    ])

    known_mask = true_targets >= 0
    results = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "top_k_values": args.top_k,
        "exact_overall_accuracy": float(
            np.mean(predictions == true_targets)
        ),
        "exact_known_accuracy": float(
            np.mean(predictions[known_mask] == true_targets[known_mask])
        ),
        "known_locations": int(known_mask.sum()),
        "unknown_locations": int((~known_mask).sum()),
        "variants": {},
    }

    for top_k in args.top_k:
        top_probabilities = probabilities[:, :top_k]
        top_classes = class_ids[:, :top_k]

        predicted_weighted = []
        predicted_unweighted = []

        for row_index in range(len(top_classes)):
            valid_centers = []
            valid_probabilities = []
            for class_id, probability in zip(
                top_classes[row_index],
                top_probabilities[row_index],
            ):
                class_id = int(class_id)
                center = class_coordinates.get(class_id)
                if center is not None:
                    valid_centers.append(center)
                    valid_probabilities.append(float(probability))
            if not valid_centers:
                continue
            centers = np.asarray(valid_centers)
            weights = np.asarray(valid_probabilities)
            predicted_weighted.append(
                spherical_weighted_coordinate(centers, weights)
            )
            predicted_unweighted.append(
                spherical_weighted_coordinate(
                    centers,
                    np.ones(len(centers)),
                )
            )

        weighted = np.asarray(predicted_weighted)
        unweighted = np.asarray(predicted_unweighted)
        count = min(len(true_coordinates), len(weighted))
        results["variants"][f"top{top_k}_weighted"] = spatial_metrics(
            true_coordinates[:count],
            weighted[:count],
        )
        results["variants"][f"top{top_k}_unweighted"] = spatial_metrics(
            true_coordinates[:count],
            unweighted[:count],
        )

    output_path = ROOT / "s2_topk_evaluation.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
