import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch_directml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from s2sphere import CellId, LatLng


ROOT = Path(__file__).resolve().parent
SEED = 42
LAT_MIN = 34.97235368159477
LAT_MAX = 70.86248042884958
LON_MIN = -23.92516980580599
LON_MAX = 31.40289276851553


def relocate_manifest_path(value: object) -> str:
    if value is None or pd.isna(value):
        return value

    path = str(value).strip()
    for old_root in ("F:\\fff", "F:/fff"):
        if path.lower().startswith(old_root.lower()):
            relative = path[len(old_root):].lstrip("\\/")
            return str(ROOT / relative)
    return path


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_coordinates(latitude: float, longitude: float) -> np.ndarray:
    return np.asarray(
        [
            (latitude - LAT_MIN) / (LAT_MAX - LAT_MIN),
            (longitude - LON_MIN) / (LON_MAX - LON_MIN),
        ],
        dtype=np.float32,
    )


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


class V2ImageDataset(Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame,
        mode: str,
        augment: bool,
        input_size: int = 224,
    ) -> None:
        self.manifest = manifest.reset_index(drop=True)
        for path_column in (
            "image_path",
            "source_image_path",
            "metadata_path",
        ):
            if path_column in self.manifest.columns:
                self.manifest[path_column] = self.manifest[path_column].map(
                    relocate_manifest_path
                )
        self.mode = mode
        self.input_size = input_size

        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        is_cached_size = (
            "image_size" in self.manifest.columns
            and (self.manifest["image_size"] == input_size).all()
        )
        if augment and is_cached_size:
            self.transform = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ColorJitter(
                        brightness=0.15,
                        contrast=0.15,
                        saturation=0.10,
                        hue=0.03,
                    ),
                    transforms.ToTensor(),
                    normalize,
                ]
            )
        elif augment:
            self.transform = transforms.Compose(
                [
                    transforms.Resize(input_size),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ColorJitter(
                        brightness=0.15,
                        contrast=0.15,
                        saturation=0.10,
                        hue=0.03,
                    ),
                    transforms.ToTensor(),
                    normalize,
                ]
            )
        elif is_cached_size:
            self.transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    normalize,
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize(input_size),
                    transforms.ToTensor(),
                    normalize,
                ]
            )

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.manifest.iloc[index]
        with Image.open(row["image_path"]) as image:
            image = image.convert("RGB")
            pixels = self.transform(image)

        if self.mode == "continuous":
            target = torch.from_numpy(
                normalize_coordinates(row["latitude"], row["longitude"])
            )
        elif self.mode == "s2":
            s2_class_columns = [
                column
                for column in row.index
                if column.endswith("_class_id")
            ]
            if len(s2_class_columns) != 1:
                raise RuntimeError(
                    f"Expected one S2 class column, found: {s2_class_columns}"
                )
            target = torch.tensor(
                int(row[s2_class_columns[0]]),
                dtype=torch.long,
            )
        else:
            raise ValueError(f"Unsupported training mode: {self.mode}")

        return pixels, target, str(row["pano_id"])


class FourViewTrainingDataset(Dataset):
    """Group one panorama's four views for a single training target."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        mode: str,
        augment: bool,
        input_size: int = 224,
    ) -> None:
        if "pano_id" not in manifest.columns:
            raise RuntimeError("Manifest does not contain pano_id")

        panorama_frames = []
        for pano_id, panorama_manifest in manifest.groupby("pano_id", sort=True):
            for path_column in (
                "image_path",
                "source_image_path",
                "metadata_path",
            ):
                if path_column in panorama_manifest.columns:
                    panorama_manifest[path_column] = panorama_manifest[
                        path_column
                    ].map(relocate_manifest_path)
            if "view" in panorama_manifest.columns:
                panorama_manifest = panorama_manifest.sort_values("view")
            unique_targets = panorama_manifest["latitude"].nunique()
            if unique_targets > 1 or panorama_manifest["longitude"].nunique() > 1:
                raise RuntimeError(
                    f"Inconsistent coordinates found for panorama {pano_id}"
                )
            if len(panorama_manifest) != 4:
                raise RuntimeError(
                    f"Expected 4 views for panorama {pano_id}, "
                    f"found {len(panorama_manifest)}"
                )
            panorama_frames.append(panorama_manifest.reset_index(drop=True))

        self.panoramas = panorama_frames
        self.mode = mode
        self.input_size = input_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.panoramas)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        panorama_manifest = self.panoramas[index]
        view_dataset = V2ImageDataset(
            panorama_manifest,
            mode=self.mode,
            augment=self.augment,
            input_size=self.input_size,
        )

        view_pixels = []
        targets = []
        pano_ids = set()
        for view_index in range(len(view_dataset)):
            pixels, target, pano_id = view_dataset[view_index]
            view_pixels.append(pixels)
            targets.append(target)
            pano_ids.add(pano_id)

        if len(pano_ids) != 1:
            raise RuntimeError("Four views resolved to inconsistent panorama IDs")

        target_tensor = torch.stack(targets)
        if not torch.equal(
            target_tensor,
            target_tensor[0].expand_as(target_tensor),
        ):
            raise RuntimeError(
                f"Inconsistent training targets for panorama "
                f"{pano_ids.pop()}"
            )

        return (
            torch.stack(view_pixels),
            targets[0],
            pano_ids.pop(),
        )


def make_model(mode: str, n_s2_classes: int) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    if mode == "continuous":
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif mode == "s2":
        model.fc = nn.Linear(model.fc.in_features, n_s2_classes)
    else:
        raise ValueError(f"Unsupported training mode: {mode}")
    return model


def denormalize_coordinates(predictions: np.ndarray) -> np.ndarray:
    predictions = np.clip(predictions, 0.0, 1.0)
    latitudes = LAT_MIN + predictions[:, 0] * (LAT_MAX - LAT_MIN)
    longitudes = LON_MIN + predictions[:, 1] * (LON_MAX - LON_MIN)
    return np.column_stack((latitudes, longitudes))


def spherical_weighted_coordinate(
    coordinates: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Return a weighted mean point on the unit sphere."""
    latitudes = np.radians(coordinates[:, 0])
    longitudes = np.radians(coordinates[:, 1])

    unit_vectors = np.column_stack(
        (
            np.cos(latitudes) * np.cos(longitudes),
            np.cos(latitudes) * np.sin(longitudes),
            np.sin(latitudes),
        )
    )
    weighted_vector = np.average(
        unit_vectors,
        axis=0,
        weights=weights,
    )
    norm = np.linalg.norm(weighted_vector)
    if norm == 0:
        return coordinates[0]

    weighted_vector /= norm
    longitude = np.degrees(np.arctan2(
        weighted_vector[1],
        weighted_vector[0],
    ))
    latitude = np.degrees(np.arcsin(
        np.clip(weighted_vector[2], -1.0, 1.0),
    ))
    return np.asarray([latitude, longitude], dtype=np.float64)


def build_s2_class_centers(
    location_manifest: pd.DataFrame,
) -> tuple[dict[int, np.ndarray], dict[int, str]]:
    class_to_coordinate = {}
    class_to_token = {}

    train_locations = location_manifest.loc[
        location_manifest["split"] == "train"
    ]
    for row in train_locations[
        ["s2_level6_class_id", "s2_level6_token"]
    ].drop_duplicates().itertuples(index=False):
        class_id = int(row.s2_level6_class_id)
        if class_id < 0:
            continue
        cell = CellId.from_token(row.s2_level6_token)
        center = cell.to_lat_lng()
        class_to_coordinate[class_id] = np.asarray(
            [center.lat().degrees, center.lng().degrees],
            dtype=np.float64,
        )
        class_to_token[class_id] = row.s2_level6_token

    return class_to_coordinate, class_to_token


@torch.no_grad()
def evaluate_continuous(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    model.eval()
    predictions = []
    targets = []

    for pixels, target, _ in loader:
        pixels = pixels.to(device)
        output = model(pixels).detach().cpu().numpy()
        predictions.append(output)
        targets.append(target.numpy())

    predicted_normalized = np.concatenate(predictions)
    target_normalized = np.concatenate(targets)
    predicted_coordinates = denormalize_coordinates(predicted_normalized)
    target_coordinates = denormalize_coordinates(target_normalized)

    distances = haversine_km(
        target_coordinates[:, 0],
        target_coordinates[:, 1],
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
def evaluate_s2(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pano_coordinates: dict[str, np.ndarray],
    class_coordinates: dict[int, np.ndarray],
) -> dict:
    model.eval()
    correct_known = 0
    known_count = 0
    all_count = 0
    all_correct = 0
    true_coordinates = []
    top1_coordinates = []
    top8_unweighted_coordinates = []
    top8_weighted_coordinates = []
    top8_inverse_coordinates = []

    for pixels, target, pano_ids in loader:
        pixels = pixels.to(device)
        target = target.to(device)
        logits = model(pixels)
        probabilities = torch.softmax(logits, dim=1)
        top_probabilities, top_classes = probabilities.topk(
            k=min(8, logits.shape[1]),
            dim=1,
        )
        predictions = top_classes[:, 0]

        all_count += target.numel()
        all_correct += int((predictions == target).sum().item())

        known_mask = target >= 0
        known_count += int(known_mask.sum().item())
        correct_known += int(
            (predictions[known_mask] == target[known_mask]).sum().item()
        )

        top_probabilities_cpu = top_probabilities.detach().cpu().numpy()
        top_classes_cpu = top_classes.detach().cpu().numpy()

        for sample_index, pano_id in enumerate(pano_ids):
            true_coordinate = pano_coordinates[pano_id]
            true_coordinates.append(true_coordinate)

            top_centers = []
            top_weights = []
            for class_id, probability in zip(
                top_classes_cpu[sample_index],
                top_probabilities_cpu[sample_index],
            ):
                class_id = int(class_id)
                center = class_coordinates.get(class_id)
                if center is None:
                    continue
                top_centers.append(center)
                top_weights.append(float(probability))

            if not top_centers:
                continue

            top_centers_array = np.asarray(top_centers)
            top_weights_array = np.asarray(top_weights)
            top_weights_array /= max(top_weights_array.sum(), 1e-12)

            top1_coordinates.append(top_centers_array[0])
            top8_unweighted_coordinates.append(
                spherical_weighted_coordinate(
                    top_centers_array,
                    np.ones(len(top_centers_array)),
                )
            )
            top8_weighted_coordinates.append(
                spherical_weighted_coordinate(
                    top_centers_array,
                    top_weights_array,
                )
            )

            top1_center = top_centers_array[0]
            lat_top = np.radians(top1_center[0])
            lon_top = np.radians(top1_center[1])
            lat_centers = np.radians(top_centers_array[:, 0])
            lon_centers = np.radians(top_centers_array[:, 1])
            center_distances = haversine_km(
                np.full(len(top_centers_array), top1_center[0]),
                np.full(len(top_centers_array), top1_center[1]),
                top_centers_array[:, 0],
                top_centers_array[:, 1],
            )
            inverse_weights = 1.0 / np.maximum(center_distances, 1.0)
            top8_inverse_coordinates.append(
                spherical_weighted_coordinate(
                    top_centers_array,
                    inverse_weights,
                )
            )

    spatial_metrics = {}
    variants = {
        "top1": top1_coordinates,
        "top8_unweighted": top8_unweighted_coordinates,
        "top8_weighted": top8_weighted_coordinates,
        "top8_inverse": top8_inverse_coordinates,
    }
    true_coordinates_array = np.asarray(true_coordinates)
    for variant_name, predicted_coordinates_list in variants.items():
        if not predicted_coordinates_list:
            continue
        predicted_coordinates_array = np.asarray(predicted_coordinates_list)
        count = min(
            len(true_coordinates_array),
            len(predicted_coordinates_array),
        )
        distances = haversine_km(
            true_coordinates_array[:count, 0],
            true_coordinates_array[:count, 1],
            predicted_coordinates_array[:count, 0],
            predicted_coordinates_array[:count, 1],
        )
        spatial_metrics[variant_name] = {
            "mean_error_km": float(distances.mean()),
            "median_error_km": float(np.median(distances)),
            "accuracy_25km": float((distances <= 25).mean()),
            "accuracy_200km": float((distances <= 200).mean()),
            "accuracy_1000km": float((distances <= 1000).mean()),
        }

    return {
        "overall_accuracy": all_correct / max(all_count, 1),
        "known_accuracy": correct_known / max(known_count, 1),
        "known_locations": known_count,
        "unknown_locations": all_count - known_count,
        "spatial": spatial_metrics,
    }


def train(args: argparse.Namespace) -> None:
    seed_everything(SEED)
    device = torch_directml.device()
    print(f"Using device: {device}")

    if args.input_size != 224:
        default_manifest = ROOT / "dataset_V2_image_s2_level6_224.csv"
        if Path(args.manifest).resolve() == default_manifest.resolve():
            args.manifest = str(ROOT / "dataset_V2_image_s2_level6.csv")
            if args.input_size == 512:
                cache_manifest = ROOT / "dataset_V2_image_s2_level6_512.csv"
                if cache_manifest.exists():
                    args.manifest = str(cache_manifest)

    manifest = pd.read_csv(args.manifest)
    for required_column in (
        "image_path",
        "pano_id",
        "latitude",
        "longitude",
        "split",
    ):
        if required_column not in manifest.columns:
            raise RuntimeError(f"Missing manifest column: {required_column}")

    for path_column in ("image_path", "source_image_path", "metadata_path"):
        if path_column in manifest.columns:
            manifest[path_column] = manifest[path_column].map(
                relocate_manifest_path
            )

    missing_images = manifest.loc[
        ~manifest["image_path"].map(lambda value: Path(value).is_file()),
        "image_path",
    ]
    if len(missing_images):
        raise FileNotFoundError(
            f"{len(missing_images)} manifest image(s) are missing. "
            f"First missing image: {missing_images.iloc[0]}"
        )

    train_manifest = manifest.loc[
        manifest["split"] == "train"
    ].copy()
    validation_manifest = manifest.loc[
        manifest["split"] == "validation"
    ].copy()
    test_manifest = manifest.loc[
        manifest["split"] == "test"
    ].copy()

    pano_coordinates = {
        str(row.pano_id): np.asarray(
            [row.latitude, row.longitude],
            dtype=np.float64,
        )
        for row in manifest[
            ["pano_id", "latitude", "longitude"]
        ].drop_duplicates("pano_id").itertuples(index=False)
    }

    s2_location_manifest_path = Path(args.location_manifest)
    s2_location_manifest = pd.read_csv(s2_location_manifest_path)
    class_coordinates, _ = build_s2_class_centers(
        s2_location_manifest
    )

    if args.training_views == 4:
        train_dataset = FourViewTrainingDataset(
            train_manifest,
            mode=args.mode,
            augment=True,
            input_size=args.input_size,
        )
        print(
            f"Four-view training enabled: "
            f"{len(train_dataset)} panoramas x 4 views"
        )
    else:
        train_dataset = V2ImageDataset(
            train_manifest,
            mode=args.mode,
            augment=True,
            input_size=args.input_size,
        )
    validation_dataset = V2ImageDataset(
        validation_manifest,
        mode=args.mode,
        augment=False,
        input_size=args.input_size,
    )
    test_dataset = V2ImageDataset(
        test_manifest,
        mode=args.mode,
        augment=False,
        input_size=args.input_size,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=False,
        persistent_workers=args.workers > 0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=False,
        persistent_workers=args.workers > 0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=False,
        persistent_workers=args.workers > 0,
    )

    if args.mode == "s2":
        s2_class_columns = [
            column
            for column in train_manifest.columns
            if column.endswith("_class_id")
        ]
        if len(s2_class_columns) != 1:
            raise RuntimeError(
                f"Expected one S2 class column, found: {s2_class_columns}"
            )
        s2_class_column = s2_class_columns[0]
        known_classes = train_manifest.loc[
            train_manifest[s2_class_column] >= 0,
            s2_class_column,
        ]
        n_s2_classes = int(known_classes.max()) + 1
        if n_s2_classes <= 0:
            raise RuntimeError("No training S2 classes found")
    else:
        n_s2_classes = 0

    model = make_model(args.mode, n_s2_classes).to(device)
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )
        state = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(state)
        model = model.to(device)
        print(f"Loaded checkpoint: {checkpoint_path}")

    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.learning_rate,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )
    elif args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(args.epochs, 1),
            eta_min=args.learning_rate * 0.01,
        )
    else:
        scheduler = None

    if args.mode == "continuous":
        criterion = nn.MSELoss()
    else:
        criterion = nn.CrossEntropyLoss(ignore_index=-1)

    lr_tag = f"lr{args.learning_rate:g}".replace("-", "m").replace(".", "p")
    experiment_tag = f"{args.optimizer}_{lr_tag}_{args.scheduler}"
    output_name = (
        f"{args.mode}_{args.input_size}_{experiment_tag}"
        if args.input_size != 224
        else f"{args.mode}_{experiment_tag}"
    )
    if args.run_name:
        run_name = re.sub(r"[^A-Za-z0-9_-]+", "_", args.run_name.strip()).strip("_")
        if not run_name:
            raise ValueError("--run-name must contain at least one letter or number")
        output_name = f"{output_name}_{run_name}"
    output_dir = ROOT / "baseline_runs" / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    total_train_batches = len(train_loader)
    print(
        f"Training samples: {len(train_dataset)} | "
        f"validation: {len(validation_dataset)} | "
        f"test: {len(test_dataset)}"
    )
    print(
        f"Batches/epoch: {total_train_batches} | "
        f"batch_size: {args.batch_size} | "
        f"workers: {args.workers}"
    )

    for epoch in range(args.epochs):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        epoch_start = time.perf_counter()
        batch_start = epoch_start

        for batch_index, (pixels, target, _) in enumerate(train_loader, start=1):
            target = target.to(device)
            optimizer.zero_grad()

            if pixels.ndim == 5:
                panorama_count, view_count = pixels.shape[:2]
                pixels = pixels.reshape(
                    panorama_count * view_count,
                    *pixels.shape[2:],
                ).to(device)
                view_logits = model(pixels)
                output = view_logits.reshape(
                    panorama_count,
                    view_count,
                    -1,
                ).mean(dim=1)
            else:
                pixels = pixels.to(device)
                output = model(pixels)

            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item()) * pixels.shape[0]
            train_count += pixels.shape[0]

            if batch_index == 1 or batch_index % args.print_every == 0 or batch_index == total_train_batches:
                elapsed = time.perf_counter() - epoch_start
                batch_elapsed = time.perf_counter() - batch_start
                throughput = batch_index * args.batch_size / max(elapsed, 1e-6)
                percent = 100.0 * batch_index / total_train_batches
                print(
                    f"Epoch {epoch + 1}/{args.epochs} "
                    f"batch {batch_index}/{total_train_batches} "
                    f"({percent:.1f}%) "
                    f"loss={loss.item():.6f} "
                    f"avg_throughput={throughput:.1f} samples/s "
                    f"elapsed={elapsed:.1f}s "
                    f"batch_time={batch_elapsed:.2f}s",
                    flush=True,
                )
                batch_start = time.perf_counter()

        train_loss = train_loss_sum / max(train_count, 1)
        epoch_elapsed = time.perf_counter() - epoch_start
        remaining_epochs = args.epochs - epoch - 1
        eta_seconds = remaining_epochs * epoch_elapsed

        if args.mode == "continuous":
            validation_metrics = evaluate_continuous(
                model,
                validation_loader,
                device,
            )
        else:
            validation_metrics = evaluate_s2(
                model,
                validation_loader,
                device,
                pano_coordinates,
                class_coordinates,
            )

        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"train_loss={train_loss:.6f} "
            f"validation={validation_metrics} "
            f"epoch_time={epoch_elapsed:.1f}s "
            f"ETA={eta_seconds:.1f}s",
            flush=True,
        )
        if scheduler is not None:
            scheduler.step()
            if hasattr(optimizer, "param_groups"):
                print(
                    f"Learning rate: "
                    f"{optimizer.param_groups[0]['lr']:.8f}",
                    flush=True,
                )
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation": validation_metrics,
            }
        )

        torch.save(
            model.state_dict(),
            output_dir / f"epoch_{epoch + 1:02d}.pt",
        )

    if args.mode == "continuous":
        test_metrics = evaluate_continuous(model, test_loader, device)
    else:
        test_metrics = evaluate_s2(
            model,
            test_loader,
            device,
            pano_coordinates,
            class_coordinates,
        )

    results = {
        "mode": args.mode,
        "input_size": args.input_size,
        "checkpoint": args.checkpoint,
        "seed": SEED,
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "optimizer": args.optimizer,
        "scheduler": args.scheduler,
        "weight_decay": args.weight_decay,
        "history": history,
        "test": test_metrics,
    }
    with (output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)

    print(f"Test metrics: {test_metrics}")
    print(f"Saved results: {output_dir / 'results.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train continuous or S2 baselines on dataset_V2."
    )
    parser.add_argument(
        "--mode",
        choices=("continuous", "s2"),
        required=True,
    )
    parser.add_argument(
        "--manifest",
        default=str(
            ROOT / "dataset_V2_image_s2_level6_224.csv"
        ),
    )
    parser.add_argument(
        "--location-manifest",
        default=str(ROOT / "dataset_V2_locations_s2_level6.csv"),
        help="Location/S2 manifest used to map class IDs to coordinates.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional suffix to keep this run's outputs separate.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument(
        "--input-size",
        type=int,
        choices=(224, 384, 512),
        default=224,
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint state_dict to load before fine-tuning.",
    )
    parser.add_argument(
        "--optimizer",
        choices=("sgd", "adamw"),
        default="sgd",
    )
    parser.add_argument(
        "--scheduler",
        choices=("none", "cosine"),
        default="none",
    )
    parser.add_argument(
        "--training-views",
        choices=(1, 4),
        type=int,
        default=4,
        help="Number of views used together during training. "
             "Validation and test always use one image per sample.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
