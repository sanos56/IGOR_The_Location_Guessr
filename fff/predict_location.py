import argparse
import math
import tempfile
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import numpy as np
import pandas as pd
import torch
import torch_directml
from PIL import Image, ImageGrab, ImageTk
from torch import nn
from torchvision import models, transforms
from s2sphere import CellId


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = (
    ROOT
    / "baseline_runs"
    / "s2_512_sgd_lr0p00025_cosine"
    / "epoch_11.pt"
)
LOCATION_MANIFEST = ROOT / "dataset_V2_locations_s2_level6.csv"
COUNTRY_CHECKPOINT = (
    ROOT
    / "baseline_runs"
    / "country_224_sgd_lr0p001_cosine"
    / "epoch_20.pt"
)

NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)
TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        NORMALIZE,
    ]
)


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
    latitude = math.degrees(
        math.asin(float(np.clip(vector[2], -1.0, 1.0)))
    )
    longitude = math.degrees(
        math.atan2(float(vector[1]), float(vector[0]))
    )
    return np.asarray([latitude, longitude], dtype=np.float64)


class LocationPredictor:
    def __init__(self, checkpoint: Path) -> None:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

        location_manifest = pd.read_csv(LOCATION_MANIFEST)
        train_locations = location_manifest.loc[
            location_manifest["split"] == "train"
        ]
        unique_class_ids = sorted(
            set(train_locations["s2_level6_class_id"].astype(int)) - {-1}
        )
        self.number_of_classes = max(unique_class_ids) + 1

        self.class_coordinates = {}
        self.class_tokens = {}
        for row in train_locations[
            ["s2_level6_class_id", "s2_level6_token"]
        ].drop_duplicates().itertuples(index=False):
            class_id = int(row.s2_level6_class_id)
            if class_id < 0:
                continue
            center = CellId.from_token(row.s2_level6_token).to_lat_lng()
            self.class_coordinates[class_id] = np.asarray(
                [center.lat().degrees, center.lng().degrees],
                dtype=np.float64,
            )
            self.class_tokens[class_id] = row.s2_level6_token

        self.device = torch_directml.device()
        self.model = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1
        )
        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            self.number_of_classes,
        )
        state = torch.load(
            checkpoint,
            map_location="cpu",
        )
        self.model.load_state_dict(state)
        self.model = self.model.to(self.device)
        self.model.eval()

        country_manifest = pd.read_csv(
            ROOT / "dataset_V2_locations_s2_level6.csv"
        )
        country_values = sorted(
            country_manifest.loc[
                country_manifest["split"] == "train",
                "country_code",
            ].dropna().unique()
        )
        self.country_to_id = {
            country: country_id
            for country_id, country in enumerate(country_values)
        }
        self.id_to_country = {
            country_id: country
            for country, country_id in self.country_to_id.items()
        }

        if not COUNTRY_CHECKPOINT.exists():
            raise FileNotFoundError(
                f"Country checkpoint not found: {COUNTRY_CHECKPOINT}"
            )
        self.country_model = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1
        )
        self.country_model.fc = nn.Linear(
            self.country_model.fc.in_features,
            len(self.country_to_id),
        )
        country_state = torch.load(
            COUNTRY_CHECKPOINT,
            map_location="cpu",
        )
        self.country_model.load_state_dict(country_state)
        self.country_model = self.country_model.to(self.device)
        self.country_model.eval()

    @torch.no_grad()
    def predict_file(self, image_path: Path) -> dict:
        with Image.open(image_path) as image:
            pixels = TRANSFORM(image.convert("RGB")).unsqueeze(0)
        pixels = pixels.to(self.device)

        country_probabilities = torch.softmax(
            self.country_model(pixels),
            dim=1,
        )[0]
        country_values, country_ids = country_probabilities.topk(
            k=min(3, country_probabilities.shape[0]),
            dim=0,
        )
        country_predictions = [
            {
                "country_code": self.id_to_country[
                    int(country_id.item())
                ],
                "probability": float(country_value.item()),
            }
            for country_value, country_id in zip(
                country_values,
                country_ids,
            )
        ]

        probabilities = torch.softmax(
            self.model(pixels),
            dim=1,
        )
        top_probability, top_class = probabilities.topk(
            k=min(8, probabilities.shape[1]),
            dim=1,
        )

        probabilities_cpu = top_probability[0].detach().cpu().numpy()
        classes_cpu = top_class[0].detach().cpu().numpy()

        valid_centers = []
        valid_probabilities = []
        top_results = []
        for class_id, probability in zip(
            classes_cpu,
            probabilities_cpu,
        ):
            class_id = int(class_id)
            center = self.class_coordinates.get(class_id)
            top_results.append(
                {
                    "class_id": class_id,
                    "token": self.class_tokens.get(class_id),
                    "probability": float(probability),
                    "latitude": (
                        float(center[0]) if center is not None else None
                    ),
                    "longitude": (
                        float(center[1]) if center is not None else None
                    ),
                }
            )
            if center is not None:
                valid_centers.append(center)
                valid_probabilities.append(float(probability))

        if not valid_centers:
            raise RuntimeError("Model returned no usable S2 classes")

        valid_centers = np.asarray(valid_centers)
        valid_probabilities = np.asarray(valid_probabilities)

        top1 = valid_centers[0]
        top8_weighted = spherical_weighted_coordinate(
            valid_centers,
            valid_probabilities,
        )

        inverse_distances = np.asarray(
            [
                1.0 / max(
                    haversine_km(
                        valid_centers[0, 0],
                        valid_centers[0, 1],
                        center[0],
                        center[1],
                    ),
                    1.0,
                )
                for center in valid_centers
            ]
        )
        top8_inverse = spherical_weighted_coordinate(
            valid_centers,
            inverse_distances,
        )

        top8_unweighted = spherical_weighted_coordinate(
            valid_centers,
            np.ones(len(valid_centers)),
        )

        return {
            "top1": top1,
            "top8_weighted": top8_weighted,
            "top8_unweighted": top8_unweighted,
            "top8_inverse": top8_inverse,
            "top_results": top_results,
            "country_predictions": country_predictions,
        }

    def predict_many(self, image_paths: list[Path]) -> dict:
        if not image_paths:
            raise ValueError("No image files selected")

        all_results = [
            self.predict_file(image_path)
            for image_path in image_paths
        ]

        combined = {}
        for variant in (
            "top1",
            "top8_weighted",
            "top8_unweighted",
            "top8_inverse",
        ):
            coordinates = np.asarray(
                [result[variant] for result in all_results]
            )
            combined[variant] = spherical_weighted_coordinate(
                coordinates,
                np.ones(len(coordinates)),
            )

        combined["top_results"] = all_results
        country_totals = np.zeros(len(self.country_to_id), dtype=np.float64)
        for result in all_results:
            country_probability_map = {}
            for item in result["country_predictions"]:
                country_probability_map[item["country_code"]] = item[
                    "probability"
                ]
            for country, country_id in self.country_to_id.items():
                country_totals[country_id] += country_probability_map.get(
                    country,
                    0.0,
                )
        country_totals /= max(len(all_results), 1)
        combined["country_predictions"] = [
            {
                "country_code": self.id_to_country[int(country_id)],
                "probability": float(
                    country_totals[int(country_id)]
                ),
            }
            for country_id in np.argsort(country_totals)[::-1][:3]
        ]
        return combined


def haversine_km(
    latitude_a: float,
    longitude_a: float,
    latitude_b: float,
    longitude_b: float,
) -> float:
    lat_a = math.radians(latitude_a)
    lon_a = math.radians(longitude_a)
    lat_b = math.radians(latitude_b)
    lon_b = math.radians(longitude_b)
    dlat = lat_b - lat_a
    dlon = lon_b - lon_a
    haversine = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(lat_a)
        * math.cos(lat_b)
        * math.sin(dlon / 2.0) ** 2
    )
    haversine = min(1.0, max(0.0, haversine))
    return 6371.0088 * 2.0 * math.asin(math.sqrt(haversine))


class PredictorApp:
    def __init__(self, root: tk.Tk, predictor: LocationPredictor) -> None:
        self.root = root
        self.predictor = predictor
        self.image_paths: list[Path] = []
        self.preview_image = None
        self.clipboard_dir = Path(tempfile.mkdtemp(
            prefix="location-predictor-"
        ))

        root.title("European Location Predictor")
        root.geometry("900x650")
        root.bind("<Control-v>", self.paste_from_clipboard)
        root.bind("<Control-V>", self.paste_from_clipboard)

        controls = ttk.Frame(root, padding=10)
        controls.pack(fill=tk.X)

        ttk.Button(
            controls,
            text="Select image or panorama views",
            command=self.select_images,
        ).pack(side=tk.LEFT)
        ttk.Button(
            controls,
            text="Predict",
            command=self.predict,
        ).pack(side=tk.LEFT, padx=8)

        self.status = tk.StringVar(value="Select 1 to 4 images")
        ttk.Label(controls, textvariable=self.status).pack(
            side=tk.LEFT,
            padx=10,
        )

        preview_frame = ttk.Frame(root, padding=10)
        preview_frame.pack(fill=tk.BOTH, expand=True)

        self.preview_label = ttk.Label(preview_frame)
        self.preview_label.pack(side=tk.LEFT)

        self.output = tk.Text(preview_frame, width=48, height=25)
        self.output.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def select_images(self) -> None:
        filenames = filedialog.askopenfilenames(
            title="Select panorama images",
            filetypes=[
                ("JPEG", "*.jpg *.jpeg"),
                ("PNG", "*.png"),
                ("All images", "*.jpg *.jpeg *.png"),
            ],
        )
        if not filenames:
            return
        self.image_paths = [
            Path(filename)
            for filename in filenames[:4]
        ]
        self.show_selected_images()

    def show_selected_images(self) -> None:
        self.status.set(
            f"{len(self.image_paths)} image(s) selected"
        )
        self.output.delete("1.0", tk.END)

        if len(self.image_paths) == 1:
            with Image.open(self.image_paths[0]) as image:
                preview = image.convert("RGB")
                preview.thumbnail((420, 420))
                self.preview_image = ImageTk.PhotoImage(preview)
                self.preview_label.configure(image=self.preview_image)
        else:
            self.preview_label.configure(image="")

    def paste_from_clipboard(self, event=None) -> str:
        try:
            clipboard = ImageGrab.grabclipboard()
        except Exception as error:
            self.status.set(f"Clipboard error: {error}")
            return "break"

        pasted_paths = []
        if isinstance(clipboard, list):
            for filename in clipboard:
                path = Path(filename)
                if path.is_file() and path.suffix.lower() in (
                    ".jpg",
                    ".jpeg",
                    ".png",
                ):
                    pasted_paths.append(path)
        elif isinstance(clipboard, Image.Image):
            timestamp = int(time.time_ns())
            pasted_path = self.clipboard_dir / f"clipboard_{timestamp}.png"
            clipboard.convert("RGB").save(
                pasted_path,
                "PNG",
            )
            pasted_paths.append(pasted_path)

        if not pasted_paths:
            self.status.set("Clipboard does not contain an image")
            return "break"

        self.image_paths = pasted_paths[:4]
        self.show_selected_images()
        self.status.set(
            f"Pasted {len(self.image_paths)} image(s) from clipboard"
        )
        return "break"

    def predict(self) -> None:
        if not self.image_paths:
            self.status.set("Select at least one image")
            return
        try:
            self.status.set("Predicting...")
            self.root.update_idletasks()
            result = self.predictor.predict_many(self.image_paths)

            lines = [
                f"Top-1: {result['top1'][0]:.6f}, {result['top1'][1]:.6f}",
                "",
                (
                    "Top-8 weighted: "
                    f"{result['top8_weighted'][0]:.6f}, "
                    f"{result['top8_weighted'][1]:.6f}"
                ),
                (
                    "Top-8 unweighted: "
                    f"{result['top8_unweighted'][0]:.6f}, "
                    f"{result['top8_unweighted'][1]:.6f}"
                ),
                (
                    "Top-8 inverse-distance: "
                    f"{result['top8_inverse'][0]:.6f}, "
                    f"{result['top8_inverse'][1]:.6f}"
                ),
                "",
                "Country guesses:",
            ]
            for country_result in result["country_predictions"]:
                lines.append(
                    f"{country_result['country_code']}: "
                    f"{country_result['probability'] * 100:.2f}%"
                )
            lines.extend([
                "",
                "Top classes:",
            ])
            for view_result in result["top_results"][:1]:
                for top_result in view_result["top_results"][:8]:
                    lines.append(
                        f"{top_result['token']}: "
                        f"{top_result['probability'] * 100:.2f}% "
                        f"({top_result['latitude']:.4f}, "
                        f"{top_result['longitude']:.4f})"
                    )

            self.output.delete("1.0", tk.END)
            self.output.insert("1.0", "\n".join(lines))
            self.status.set("Prediction complete")
        except Exception as error:
            self.status.set(f"Error: {error}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict European coordinates from Street View images."
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictor = LocationPredictor(Path(args.checkpoint))
    root = tk.Tk()
    PredictorApp(root, predictor)
    root.mainloop()


if __name__ == "__main__":
    main()
