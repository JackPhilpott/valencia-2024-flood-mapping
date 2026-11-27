"""Downloads of open vector data: the study area (IGN) and the Copernicus EMS reference (EMSR773)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
import requests

from vfm.settings import path

TIMEOUT = 300
USER_AGENT = "valencia-2024-flood-mapping (open-data research script)"


def study_area_codes(cfg: dict) -> dict[str, dict]:
    """INE code -> {'name', 'groups'} for every municipality in the study area."""
    out: dict[str, dict] = {}
    for group, members in cfg["study_area"]["groups"].items():
        for code, name in members.items():
            entry = out.setdefault(str(code), {"name": name, "groups": []})
            entry["groups"].append(group)
    return out


def ign_resource_id(ine_code: str) -> str:
    """IGN INSPIRE AdministrativeUnit id of a municipality (country 34, level 10, province, INE code)."""
    return f"AU_ADMINISTRATIVEUNIT_3410{ine_code[:2]}{ine_code}"


def fetch_study_area(cfg: dict) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Download the listed municipalities from the IGN WFS; save them and their union to data/."""
    codes = study_area_codes(cfg)
    crs = cfg["grid"]["crs"]
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": "au:AdministrativeUnit",
        "srsName": crs,
        "resourceId": ",".join(ign_resource_id(c) for c in sorted(codes)),
    }
    r = requests.get(cfg["study_area"]["wfs"], params=params, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    gml = path(cfg, "cache") / "ign_municipalities.gml"
    gml.write_bytes(r.content)
    raw = pyogrio.read_dataframe(gml, encoding="utf-8")
    raw["ine"] = raw["nationalCode"].astype(str).str[-5:]
    missing = set(codes) - set(raw["ine"])
    if missing:
        raise RuntimeError(f"IGN WFS did not return municipalities {sorted(missing)}")
    munis = raw[raw["ine"].isin(codes)].copy()
    munis = munis.set_crs(crs, allow_override=True) if munis.crs is None else munis.to_crs(crs)
    munis["name"] = munis["ine"].map(lambda c: codes[c]["name"])
    munis["groups"] = munis["ine"].map(lambda c: ";".join(codes[c]["groups"]))
    munis["area_km2"] = (munis.area / 1e6).round(2)
    munis = munis[["ine", "name", "groups", "area_km2", "geometry"]].sort_values("ine").reset_index(drop=True)
    tol = cfg["study_area"]["simplify_m"]
    munis["geometry"] = munis.geometry.simplify(tol, preserve_topology=True)
    union = gpd.GeoDataFrame(
        {"name": ["Study area"], "municipalities": [len(munis)]},
        geometry=[munis.geometry.union_all()],
        crs=crs,
    )
    union["area_km2"] = (union.area / 1e6).round(1)
    data = path(cfg, "data")
    munis.to_crs(4326).to_file(data / "study_area_municipalities.geojson", driver="GeoJSON")
    union.to_crs(4326).to_file(data / "study_area.geojson", driver="GeoJSON")
    return munis, union


def load_study_area(cfg: dict) -> gpd.GeoDataFrame:
    return gpd.read_file(path(cfg, "data") / "study_area.geojson").to_crs(cfg["grid"]["crs"])


def fetch_cems(cfg: dict) -> dict[str, Path]:
    """Download each EMSR773 delineation package once and unpack its vector layers to cache/cems/<key>/."""
    out = {}
    for product in cfg["validation"]["products"]:
        folder = path(cfg, "cache") / "cems" / product["key"]
        if not any(folder.glob("*observedEventA*.shp")):
            folder.mkdir(parents=True, exist_ok=True)
            r = requests.get(product["zip"], timeout=TIMEOUT, headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                for name in z.namelist():
                    stem = Path(name).name
                    keep = any(k in stem for k in ("observedEventA", "imageFootprintA", "areaOfInterestA", "_source_"))
                    if keep and not name.endswith("/") and not stem.endswith((".lyr", ".sld")):
                        (folder / stem).write_bytes(z.read(name))
        out[product["key"]] = folder
    return out


def read_cems_layer(folder: Path, layer: str, crs: str) -> gpd.GeoDataFrame | pd.DataFrame:
    if layer == "source":
        return pyogrio.read_dataframe(next(folder.glob("*_source_v*.dbf")), read_geometry=False)
    return pyogrio.read_dataframe(next(folder.glob(f"*_{layer}_v*.shp"))).to_crs(crs)


def fetch_turia_channel(cfg: dict) -> gpd.GeoDataFrame:
    """The new Turia channel (Plan Sur diversion) from OpenStreetMap, cached in cache/ (ODbL; not committed).

    Seed: the river-water polygon named in config; then every natural=water, water=river polygon connected to
    the set within connect_m, transitively; then polygons centred west of the diversion are dropped.
    """
    import shapely
    from shapely.geometry import Polygon

    c = cfg["posthoc"]["turia_channel"]
    out = path(cfg, "cache") / "osm_turia_channel.geojson"
    if out.exists():
        return gpd.read_file(out).to_crs(cfg["grid"]["crs"])
    s, w, n, e = c["bbox_lat_lon"]
    query = f'[out:json][timeout:90];way["natural"="water"]["water"="river"]({s},{w},{n},{e});out geom;'
    r = requests.post(c["overpass"], data={"data": query}, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    rows = []
    for el in r.json()["elements"]:
        pts = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
        if len(pts) > 3 and pts[0] == pts[-1]:
            rows.append({"osm_id": el["id"], "name": el.get("tags", {}).get("name"), "geometry": Polygon(pts)})
    g = gpd.GeoDataFrame(rows, crs=4326)
    g = g.to_crs(cfg["grid"]["crs"])
    lon = g.geometry.centroid.to_crs(4326).x
    chosen = set(g.index[g["name"] == c["seed_name"]])
    if not chosen:
        raise RuntimeError(f"no OSM polygon named {c['seed_name']!r}")
    grown = True
    while grown:
        zone = shapely.union_all(g.geometry[list(chosen)].values).buffer(c["connect_m"])
        new = {i for i in g.index if i not in chosen and g.geometry[i].intersects(zone)}
        chosen |= new
        grown = bool(new)
    keep = [i for i in sorted(chosen) if lon[i] >= c["exclude_west_of_lon"]]
    channel = g.loc[keep].reset_index(drop=True)
    channel.to_crs(4326).to_file(out, driver="GeoJSON")
    return channel
