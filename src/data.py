"""Loading and joining the three raw tables (click, search, points)."""
import struct

import numpy as np
import pandas as pd

from .config import DATA_DIR


def parse_wkb_points(hex_series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised (E)WKB Point parser -> (lon, lat).

    Handles both plain WKB ('0101000000' + 16 bytes) and EWKB with SRID ('0101000020E6100000' + 16 bytes).
    """
    hexes = hex_series.to_numpy(dtype=object)
    lon = np.full(len(hexes), np.nan)
    lat = np.full(len(hexes), np.nan)
    lengths = np.array([len(h) if isinstance(h, str) else 0 for h in hexes])
    for length, start in ((42, 10), (50, 18)):
        idx = np.where(lengths == length)[0]
        if len(idx) == 0:
            continue
        assert all(hexes[i].startswith("01") for i in idx[:1000]), "big-endian WKB not expected"
        raw = bytes.fromhex("".join(hexes[i][start:start + 32] for i in idx))
        xy = np.frombuffer(raw, dtype="<f8").reshape(-1, 2)
        lon[idx], lat[idx] = xy[:, 0], xy[:, 1]
    return lon, lat


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (df, points). df has one row per search impression, sorted by time."""
    click = pd.read_csv(DATA_DIR / "click.csv")
    search = pd.read_csv(DATA_DIR / "search.csv")
    points = pd.read_csv(DATA_DIR / "points.csv")

    # Each search shows exactly one point -> this is impression-level CTR prediction, not query-level ranking.
    assert click["search_id"].is_unique and search["search_id"].is_unique

    search["search_lon"], search["search_lat"] = parse_wkb_points(search["location"])
    points["point_lon"], points["point_lat"] = parse_wkb_points(points["location"])

    df = (
        click.merge(search.drop(columns="location"), on="search_id", how="left", validate="1:1")
        .merge(points.drop(columns="location"), on="point_id", how="left", validate="m:1")
    )
    df["time"] = pd.to_datetime(df["time"], format="mixed")
    df = df.sort_values(["time", "search_id"], kind="stable").reset_index(drop=True)
    return df, points
