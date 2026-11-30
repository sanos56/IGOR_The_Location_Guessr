import csv
import json
import math
import os
import tkinter as tk
from collections import Counter
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Polygon
from s2sphere import Cell, CellId, LatLng, LatLngRect, RegionCoverer


EUROPE_BOUNDS = (-25.0, 45.0, 34.0, 72.0)  # west, east, south, north
EARTH_RADIUS_KM = 6371.0
MAX_COVER_CELLS = 400_000


class S2EuropeExplorer:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("S2 Europe Division Explorer")
        self.root.geometry("1200x760")
        self.root.minsize(700, 500)

        self.location_points = []
        self.location_path = None
        self.update_timer = None

        controls = ttk.Frame(root, padding=8)
        controls.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(controls, text="S2 level").pack(side=tk.LEFT)
        self.level_var = tk.IntVar(value=8)
        self.level_scale = tk.Scale(
            controls,
            from_=4,
            to=18,
            orient=tk.HORIZONTAL,
            variable=self.level_var,
            length=360,
            command=self.on_level_changed,
        )
        self.level_scale.pack(side=tk.LEFT, padx=(8, 12))

        self.level_label = ttk.Label(controls, text="8")
        self.level_label.pack(side=tk.LEFT)

        ttk.Button(controls, text="Load locations", command=self.load_locations).pack(
            side=tk.LEFT, padx=(18, 6)
        )
        ttk.Button(controls, text="Clear locations", command=self.clear_locations).pack(
            side=tk.LEFT, padx=6
        )
        ttk.Button(controls, text="Save snapshot", command=self.save_snapshot).pack(
            side=tk.LEFT, padx=6
        )

        self.stats_var = tk.StringVar(
            value="Move the S2 level slider to calculate Europe coverage."
        )
        stats = ttk.Label(root, textvariable=self.stats_var, padding=(10, 4))
        stats.pack(side=tk.TOP, fill=tk.X)

        plot_frame = ttk.Frame(root)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.figure, self.axis = plt.subplots(figsize=(12, 7.4))
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.load_country_boundaries()

    def on_level_changed(self, _value):
        self.level_label.configure(text=str(self.level_var.get()))
        if self.update_timer is not None:
            self.root.after_cancel(self.update_timer)
        self.update_timer = self.root.after(300, self.draw)

    def load_country_boundaries(self):
        geojson_path = Path(__file__).with_name("natural-earth-europe.geojson")
        if not geojson_path.exists():
            return

        try:
            with geojson_path.open("r", encoding="utf-8") as source:
                world = json.load(source)
        except (OSError, json.JSONDecodeError):
            return

        west, east, south, north = EUROPE_BOUNDS
        for feature in world.get("features", []):
            geometry = feature.get("geometry") or {}
            coordinates = geometry.get("coordinates") or []
            polygons = (
                coordinates
                if geometry.get("type") == "MultiPolygon"
                else [coordinates]
            )
            for polygon in polygons:
                if not polygon:
                    continue
                ring = polygon[0]
                xs = [point[0] for point in ring]
                ys = [point[1] for point in ring]
                if max(xs) < west or min(xs) > east or max(ys) < south or min(ys) > north:
                    continue
                self.axis.add_patch(
                    Polygon(
                        ring,
                        closed=True,
                        facecolor="#f3f1ea",
                        edgecolor="#9a9a9a",
                        linewidth=0.45,
                        zorder=1,
                    )
                )

    def get_location_records(self, data):
        if isinstance(data, dict):
            if "customCoordinates" in data:
                return data["customCoordinates"]
            if "locations" in data:
                return data["locations"]
            if "features" in data:
                return data["features"]
            return [data]
        if isinstance(data, list):
            return data
        return []

    def extract_lat_lng(self, record):
        if not isinstance(record, dict):
            return None

        latitude = record.get("lat")
        if latitude is None:
            latitude = record.get("latitude")
        longitude = record.get("lng")
        if longitude is None:
            longitude = record.get("lon", record.get("longitude"))

        if "geometry" in record and isinstance(record["geometry"], dict):
            coordinates = record["geometry"].get("coordinates")
            if coordinates and len(coordinates) >= 2:
                longitude = longitude if longitude is not None else coordinates[0]
                latitude = latitude if latitude is not None else coordinates[1]

        try:
            latitude = float(latitude)
            longitude = float(longitude)
        except (TypeError, ValueError):
            return None

        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            return None
        return latitude, longitude

    def load_locations(self):
        path = filedialog.askopenfilename(
            title="Load location data",
            filetypes=[
                ("Location files", "*.json *.csv"),
                ("JSON", "*.json"),
                ("CSV", "*.csv"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        points = []
        suffix = Path(path).suffix.lower()
        try:
            if suffix == ".csv":
                with open(path, "r", encoding="utf-8-sig", newline="") as source:
                    reader = csv.DictReader(source)
                    for row in reader:
                        point = self.extract_lat_lng(row)
                        if point:
                            points.append(point)
            else:
                with open(path, "r", encoding="utf-8") as source:
                    data = json.load(source)
                for record in self.get_location_records(data):
                    point = self.extract_lat_lng(record)
                    if point:
                        points.append(point)
        except (OSError, json.JSONDecodeError) as error:
            messagebox.showerror("Location load failed", str(error))
            return

        if not points:
            messagebox.showwarning(
                "No locations found",
                "No records with usable latitude/longitude fields were found.",
            )
            return

        self.location_points = points
        self.location_path = path
        self.draw()

    def clear_locations(self):
        self.location_points = []
        self.location_path = None
        self.draw()

    def save_snapshot(self):
        path = filedialog.asksaveasfilename(
            title="Save map snapshot",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf")],
        )
        if path:
            self.figure.savefig(path, dpi=180, bbox_inches="tight")

    def draw(self):
        self.update_timer = None
        level = self.level_var.get()
        self.axis.clear()

        west, east, south, north = EUROPE_BOUNDS
        self.axis.set_xlim(west, east)
        self.axis.set_ylim(south, north)
        self.axis.set_aspect("equal", adjustable="box")
        self.axis.set_facecolor("#dbeaf2")
        self.axis.grid(True, linewidth=0.35, alpha=0.35, zorder=0)
        self.axis.set_xlabel("Longitude")
        self.axis.set_ylabel("Latitude")

        self.load_country_boundaries()

        rectangle = LatLngRect.from_point_pair(
            LatLng.from_degrees(south, west),
            LatLng.from_degrees(north, east),
        )
        coverer = RegionCoverer()
        coverer.min_level = level
        coverer.max_level = level
        coverer.max_cells = MAX_COVER_CELLS
        covering = coverer.get_covering(rectangle)

        cell_counts = Counter()
        for latitude, longitude in self.location_points:
            point = LatLng.from_degrees(latitude, longitude)
            cell_id = CellId.from_lat_lng(point).parent(level)
            cell_counts[cell_id] += 1

        max_count = max(cell_counts.values(), default=1)
        drawn = 0
        for cell_id in covering:
            cell = Cell(cell_id)
            vertices = []
            for index in range(4):
                lat_lng = LatLng.from_point(cell.get_vertex(index))
                vertices.append((lat_lng.lng().degrees, lat_lng.lat().degrees))

            count = cell_counts.get(cell_id, 0)
            if count:
                intensity = 0.25 + 0.75 * (count / max_count)
                facecolor = (1.0 - 0.72 * intensity, 0.42, 0.14)
            else:
                facecolor = (0.8, 0.9, 1.0, 0.10)

            self.axis.add_patch(
                Polygon(
                    vertices,
                    closed=True,
                    facecolor=facecolor,
                    edgecolor="#517894",
                    linewidth=0.16,
                    alpha=0.72 if count else 0.25,
                    zorder=3,
                )
            )
            drawn += 1

        if self.location_points:
            lats = [point[0] for point in self.location_points]
            lngs = [point[1] for point in self.location_points]
            self.axis.scatter(
                lngs,
                lats,
                s=5,
                c="#d62828",
                edgecolors="white",
                linewidths=0.15,
                alpha=0.75,
                zorder=5,
            )

        area_km2 = cell_id_average_area_km2(level)
        occupied = len(cell_counts)
        counts = list(cell_counts.values())
        median = sorted(counts)[len(counts) // 2] if counts else 0
        max_locations = max(counts, default=0)

        truncation_note = ""
        if drawn >= MAX_COVER_CELLS:
            truncation_note = " Coverage was capped at 400,000 cells."

        source_note = ""
        if self.location_path:
            source_note = f" Locations: {len(self.location_points):,} from {Path(self.location_path).name}."
        else:
            source_note = f" Locations: {len(self.location_points):,}."

        self.stats_var.set(
            f"S2 level {level} | Europe cells: {drawn:,} | "
            f"Approx. cell area: {area_km2:.4g} km^2"
            f"{source_note} Occupied S2 cells: {occupied:,} | "
            f"Median locations/cell: {median:,} | Maximum: {max_locations:,}.{truncation_note}"
        )
        self.axis.set_title(
            f"Europe S2 Grid - Level {level}",
            fontsize=13,
            fontweight="bold",
        )
        self.canvas.draw_idle()


def cell_id_average_area_km2(level: int) -> float:
    cell_id = CellId.from_lat_lng(LatLng.from_degrees(50.0, 10.0)).parent(level)
    return Cell(cell_id).average_area() * EARTH_RADIUS_KM ** 2


def main():
    root = tk.Tk()
    root.withdraw()
    explorer = S2EuropeExplorer(root)

    def show_window():
        root.deiconify()
        root.lift()
        root.focus_force()
        root.attributes("-topmost", True)
        root.after(500, lambda: root.attributes("-topmost", False))
        explorer.draw()

    root.after(100, show_window)
    root.mainloop()


if __name__ == "__main__":
    main()
