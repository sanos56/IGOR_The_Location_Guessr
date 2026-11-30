import argparse
import json
import random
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


ROOT = Path(__file__).resolve().parent
SEED = 42
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class V2ImageDataset(Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame,
        augment: bool,
        country_to_id: dict[str, int],
        input_size: int = 224,
    ) -> None:
        self.manifest = manifest.reset_index(drop=True)
        self.country_to_id = country_to_id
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

        country = str(row["country_code"])
        if country not in self.country_to_id:
            raise RuntimeError(f"Unknown country code in dataset: {country}")
        target = torch.tensor(
            self.country_to_id[country],
            dtype=torch.long,
        )

        return pixels, target, str(row["pano_id"])


def make_model(number_of_countries: int) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, number_of_countries)
    return model


@torch.no_grad()
def evaluate_country(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    id_to_country: dict[int, str],
) -> dict:
    model.eval()
    correct = 0
    total = 0
    confusion = {}

    for pixels, target, _ in loader:
        pixels = pixels.to(device)
        target = target.to(device)
        predictions = model(pixels).argmax(dim=1)
        correct += int((predictions == target).sum().item())
        total += target.numel()

        for true_id, predicted_id in zip(
            target.detach().cpu().tolist(),
            predictions.detach().cpu().tolist(),
        ):
            true_country = id_to_country[true_id]
            predicted_country = id_to_country[predicted_id]
            confusion[(true_country, predicted_country)] = (
                confusion.get((true_country, predicted_country), 0) + 1
            )

    per_country = {}
    for country in sorted(id_to_country.values()):
        true_positive = confusion.get((country, country), 0)
        actual = sum(
            count
            for (true_country, _), count in confusion.items()
            if true_country == country
        )
        predicted = sum(
            count
            for (_, predicted_country), count in confusion.items()
            if predicted_country == country
        )
        precision = true_positive / max(predicted, 1)
        recall = true_positive / max(actual, 1)
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        per_country[country] = {
            "support": actual,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return {
        "accuracy": correct / max(total, 1),
        "macro_f1": float(
            np.mean([metrics["f1"] for metrics in per_country.values()])
        ),
        "weighted_f1": float(
            sum(
                metrics["f1"] * metrics["support"]
                for metrics in per_country.values()
            ) / max(total, 1)
        ),
        "per_country": per_country,
        "most_common_errors": sorted(
            (
                {
                    "true_country": true_country,
                    "predicted_country": predicted_country,
                    "count": count,
                }
                for (true_country, predicted_country), count in confusion.items()
                if true_country != predicted_country
            ),
            key=lambda error: error["count"],
            reverse=True,
        )[:20],
    }


def train(args: argparse.Namespace) -> None:
    seed_everything(SEED)
    device = torch_directml.device()
    print(f"Using device: {device}")

    if args.input_size != 224:
        cache_manifest = ROOT / f"dataset_V2_image_s2_level6_{args.input_size}.csv"
        source_manifest = ROOT / "dataset_V2_image_s2_level6.csv"
        if cache_manifest.exists():
            args.manifest = str(cache_manifest)
        elif Path(args.manifest).name.endswith("_224.csv"):
            args.manifest = str(source_manifest)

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

    if manifest["country_code"].isna().any():
        raise RuntimeError("Every country baseline row must have country_code")

    train_countries = sorted(
        manifest.loc[manifest["split"] == "train", "country_code"].dropna().unique()
    )
    if not train_countries:
        raise RuntimeError("Training split has no country labels")
    country_to_id = {
        country: country_id
        for country_id, country in enumerate(train_countries)
    }
    id_to_country = {
        country_id: country
        for country, country_id in country_to_id.items()
    }

    unseen_countries = sorted(
        set(manifest["country_code"].dropna().unique()) - set(train_countries)
    )
    if unseen_countries:
        raise RuntimeError(
            f"Validation/test countries are absent from training: {unseen_countries}"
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

    train_dataset = V2ImageDataset(
        train_manifest,
        augment=True,
        country_to_id=country_to_id,
        input_size=args.input_size,
    )
    validation_dataset = V2ImageDataset(
        validation_manifest,
        augment=False,
        country_to_id=country_to_id,
        input_size=args.input_size,
    )
    test_dataset = V2ImageDataset(
        test_manifest,
        augment=False,
        country_to_id=country_to_id,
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

    model = make_model(len(train_countries)).to(device)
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

    criterion = nn.CrossEntropyLoss()

    lr_tag = f"lr{args.learning_rate:g}".replace("-", "m").replace(".", "p")
    experiment_tag = (
        f"{args.optimizer}_{lr_tag}_{args.scheduler}"
    )
    output_dir = (
        ROOT
        / "baseline_runs"
        / f"country_{args.input_size}_{experiment_tag}"
    )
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
            pixels = pixels.to(device)
            target = target.to(device)
            optimizer.zero_grad()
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

        validation_metrics = evaluate_country(
            model,
            validation_loader,
            device,
            id_to_country,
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

    test_metrics = evaluate_country(
        model,
        test_loader,
        device,
        id_to_country,
    )

    results = {
        "mode": "country",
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
        description="Train a country classifier on dataset_V2."
    )
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "dataset_V2_image_s2_level6_224.csv"),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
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
        default="cosine",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
