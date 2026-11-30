import argparse
import json
import time
from pathlib import Path

import requests


NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
REQUEST_TIMEOUT_SECONDS = 30
REQUEST_DELAY_SECONDS = 1.1

CITIES = [
    ("Amsterdam", "Netherlands"),
    ("Antwerp", "Belgium"),
    ("Athens", "Greece"),
    ("Barcelona", "Spain"),
    ("Belgrade", "Serbia"),
    ("Berlin", "Germany"),
    ("Birmingham", "United Kingdom"),
    ("Bilbao", "Spain"),
    ("Bratislava", "Slovakia"),
    ("Brussels", "Belgium"),
    ("Bucharest", "Romania"),
    ("Budapest", "Hungary"),
    ("Cluj-Napoca", "Romania"),
    ("Cologne", "Germany"),
    ("Copenhagen", "Denmark"),
    ("Dublin", "Ireland"),
    ("Edinburgh", "United Kingdom"),
    ("Florence", "Italy"),
    ("Frankfurt", "Germany"),
    ("Gdansk", "Poland"),
    ("Geneva", "Switzerland"),
    ("Glasgow", "United Kingdom"),
    ("Gothenburg", "Sweden"),
    ("Hamburg", "Germany"),
    ("Helsinki", "Finland"),
    ("Lisbon", "Portugal"),
    ("Liverpool", "United Kingdom"),
    ("London", "United Kingdom"),
    ("Lyon", "France"),
    ("Madrid", "Spain"),
    ("Manchester", "United Kingdom"),
    ("Marseille", "France"),
    ("Milan", "Italy"),
    ("Munich", "Germany"),
    ("Naples", "Italy"),
    ("Nice", "France"),
    ("Oslo", "Norway"),
    ("Palermo", "Italy"),
    ("Paris", "France"),
    ("Porto", "Portugal"),
    ("Poznan", "Poland"),
    ("Prague", "Czechia"),
    ("Reykjavik", "Iceland"),
    ("Riga", "Latvia"),
    ("Rome", "Italy"),
    ("Rotterdam", "Netherlands"),
    ("Seville", "Spain"),
    ("Sofia", "Bulgaria"),
    ("Stockholm", "Sweden"),
    ("Strasbourg", "France"),
    ("Tallinn", "Estonia"),
    ("Thessaloniki", "Greece"),
    ("Tirana", "Albania"),
    ("Turin", "Italy"),
    ("Valencia", "Spain"),
    ("Vienna", "Austria"),
    ("Vilnius", "Lithuania"),
    ("Warsaw", "Poland"),
    ("Wroclaw", "Poland"),
    ("Zagreb", "Croatia"),
    ("Zurich", "Switzerland"),
]


def fetch_city_boundary(city: str, country: str) -> dict | None:
    params = {
        "q": f"{city}, {country}",
        "format": "jsonv2",
        "polygon_geojson": 1,
        "addressdetails": 1,
        "limit": 5,
    }
    headers = {
        "User-Agent": "European-Urban-Dataset-Research/1.0",
        "Accept-Language": "en",
    }

    response = requests.get(
        NOMINATIM_URL,
        params=params,
        headers=headers,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    results = response.json()
    if not results:
        return None

    administrative_classes = {
        "boundary": 3,
        "place": 2,
    }
    candidates = []
    for result in results:
        geometry = result.get("geojson")
        if not geometry or geometry["type"] not in ("Polygon", "MultiPolygon"):
            continue
        rank = administrative_classes.get(result.get("category"), 0)
        if result.get("addresstype") in ("city", "municipality", "administrative"):
            rank += 2
        candidates.append((rank, result, geometry))

    if not candidates:
        return None

    _, result, geometry = max(candidates, key=lambda candidate: candidate[0])

    return {
        "type": "Feature",
        "properties": {
            "name": city,
            "country": country,
            "source": "OpenStreetMap via Nominatim",
            "license": "ODbL",
            "osm_type": result.get("osm_type"),
            "osm_id": result.get("osm_id"),
            "display_name": result.get("display_name"),
        },
        "geometry": geometry,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate European urban city boundaries in GeoJSON format."
    )
    parser.add_argument(
        "--output",
        default="European urban polygons.json",
        help="Output FeatureCollection path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional city count limit for testing.",
    )
    args = parser.parse_args()

    cities = CITIES[: args.limit] if args.limit > 0 else CITIES
    features = []
    failed = []

    for index, (city, country) in enumerate(cities, start=1):
        print(f"[{index}/{len(cities)}] Fetching {city}, {country}")
        try:
            feature = fetch_city_boundary(city, country)
            if feature:
                features.append(feature)
            else:
                failed.append(f"{city}, {country}")
        except requests.RequestException as error:
            print(f"  Request failed: {error}")
            failed.append(f"{city}, {country}")

        if index < len(cities):
            time.sleep(REQUEST_DELAY_SECONDS)

    collection = {
        "type": "FeatureCollection",
        "features": features,
    }
    output_path = Path(args.output)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(collection, handle, ensure_ascii=False)

    print(f"\nSaved {len(features)} city polygons to {output_path}")
    if failed:
        print(f"Failed or missing polygons: {len(failed)}")
        for city in failed:
            print(f"  - {city}")


if __name__ == "__main__":
    main()
