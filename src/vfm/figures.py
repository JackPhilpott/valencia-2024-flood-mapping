"""Map figures: Part 1 (radar before and after, flood extent with the CEMS outline) and Part 2 (buildings)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from vfm import detect as D  # noqa: E402

# Categorical slots 1-3 of the reference palette (validated all-pairs), plus neutrals.
FLOOD_BLUE = "#257de0"
FLOOD_PADDY_AQUA = "#00b894"
SEASONAL_ORANGE = "#f47230"
PERMANENT_GREY = "#5f6b73"
TEXT = "#191919"
TEXT_2 = "#666666"


def _extent(grid, row0=0, col0=0, h=None, w=None):
    h = grid.height if h is None else h
    w = grid.width if w is None else w
    west = grid.west + col0 * grid.cell
    north = grid.north - row0 * grid.cell
    return (west, west + w * grid.cell, north - h * grid.cell, north)


def class_rgba(cls: np.ndarray) -> np.ndarray:
    """RGBA image of the flood classes; everything else transparent."""
    colours = {
        D.FLOOD: FLOOD_BLUE,
        D.FLOOD_RICE: FLOOD_PADDY_AQUA,
        D.RICE_SEASONAL: SEASONAL_ORANGE,
        D.PERMANENT_WATER: PERMANENT_GREY,
    }
    out = np.zeros((*cls.shape, 4), dtype=np.float32)
    for k, hexc in colours.items():
        rgb = matplotlib.colors.to_rgb(hexc)
        m = cls == k
        out[m, :3] = rgb
        out[m, 3] = 1.0
    return out


def block_mode(cls: np.ndarray, f: int) -> np.ndarray:
    """Downsample a class raster by f, keeping a detected class if any pixel in the block has it."""
    h, w = (cls.shape[0] // f) * f, (cls.shape[1] // f) * f
    blocks = cls[:h, :w].reshape(h // f, f, w // f, f)
    out = np.full((h // f, w // f), D.NOT_FLOODED, dtype=np.uint8)
    # Precedence for display: flood, flood in paddy, seasonal, permanent water.
    for k in (D.PERMANENT_WATER, D.RICE_SEASONAL, D.FLOOD_RICE, D.FLOOD):
        out[(blocks == k).any(axis=(1, 3))] = k
    return out


def db_preview(db_int16: np.ndarray, f: int, scale: float, nodata: int) -> np.ndarray:
    h, w = (db_int16.shape[0] // f) * f, (db_int16.shape[1] // f) * f
    a = db_int16[:h:f, :w:f].astype(np.float32) / scale
    a[db_int16[:h:f, :w:f] == nodata] = np.nan
    return a


def phase1_map(
    out_png: Path,
    grid,
    baseline_db: np.ndarray,
    post_db: np.ndarray,
    classes: np.ndarray,
    area: gpd.GeoDataFrame,
    cems: gpd.GeoDataFrame,
    titles: dict,
    zoom_box: tuple[float, float, float, float],
    s1_scale: float,
    s1_nodata: int,
    credits: str,
    f: int = 3,
) -> Path:
    grey = plt.get_cmap("gray").copy()
    grey.set_bad("white")
    fig, axes = plt.subplots(1, 4, figsize=(17, 7.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.35]})
    ext = _extent(grid, h=(grid.height // f) * f, w=(grid.width // f) * f)
    for ax, db, title in ((axes[0], baseline_db, titles["baseline"]), (axes[1], post_db, titles["post"])):
        ax.imshow(db_preview(db, f, s1_scale, s1_nodata), cmap=grey, vmin=-25, vmax=0, extent=ext, interpolation="nearest")
        area.boundary.plot(ax=ax, color="#ffd23f", linewidth=0.6)
        ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")

    ax = axes[2]
    post_light = db_preview(post_db, f, s1_scale, s1_nodata)
    ax.imshow(post_light, cmap=grey, vmin=-40, vmax=10, extent=ext, interpolation="nearest", alpha=0.55)
    ax.imshow(class_rgba(block_mode(classes, f)), extent=ext, interpolation="nearest")
    cems.boundary.plot(ax=ax, color=TEXT, linewidth=0.35)
    area.boundary.plot(ax=ax, color=TEXT_2, linewidth=0.6)
    zx0, zy0, zx1, zy1 = zoom_box
    ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, edgecolor="#d1006c", linewidth=1.1))
    ax.set_title(titles["detected"], fontsize=9.5, color=TEXT, loc="left")

    # Zoom at full 10 m resolution.
    ax = axes[3]
    c0 = int((zx0 - grid.west) / grid.cell)
    c1 = int((zx1 - grid.west) / grid.cell)
    r0 = int((grid.north - zy1) / grid.cell)
    r1 = int((grid.north - zy0) / grid.cell)
    zext = _extent(grid, r0, c0, r1 - r0, c1 - c0)
    zpost = post_db[r0:r1, c0:c1].astype(np.float32) / s1_scale
    zpost[post_db[r0:r1, c0:c1] == s1_nodata] = np.nan
    ax.imshow(zpost, cmap=grey, vmin=-40, vmax=10, extent=zext, interpolation="nearest", alpha=0.55)
    ax.imshow(class_rgba(classes[r0:r1, c0:c1]), extent=zext, interpolation="nearest")
    cems.boundary.plot(ax=ax, color=TEXT, linewidth=0.5)
    area.boundary.plot(ax=ax, color=TEXT_2, linewidth=0.8)
    ax.set_xlim(zx0, zx1)
    ax.set_ylim(zy0, zy1)
    ax.set_title(titles["zoom"], fontsize=9.5, color=TEXT, loc="left")
    for s in ax.spines.values():
        s.set_edgecolor("#d1006c")
        s.set_linewidth(1.1)

    for ax in axes[:3]:
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_aspect("equal")
    # 5 km scale bar on the full-area panel.
    ax = axes[2]
    x0, y0 = ext[0] + 1500, ext[2] + 1500
    ax.plot([x0, x0 + 5000], [y0, y0], color=TEXT, linewidth=2)
    ax.text(x0 + 2500, y0 + 600, "5 km", ha="center", fontsize=8, color=TEXT)
    ax = axes[3]
    x0, y0 = zx0 + 400, zy0 + 400
    ax.plot([x0, x0 + 1000], [y0, y0], color=TEXT, linewidth=2)
    ax.text(x0 + 500, y0 + 150, "1 km", ha="center", fontsize=8, color=TEXT)

    handles = [
        Patch(facecolor=FLOOD_BLUE, label="Flood extent, Sentinel-1 (outside rice paddies)"),
        Patch(facecolor=FLOOD_PADDY_AQUA, label="Flood extent in rice paddies (not seen in 2023)"),
        Patch(facecolor=SEASONAL_ORANGE, label="Paddy water also seen in 2023: seasonal, left out"),
        Patch(facecolor=PERMANENT_GREY, label="Permanent water (JRC GSW), masked"),
        Line2D([0], [0], color=TEXT, linewidth=1, label="CEMS EMSR773 'Flooded area' (31 Oct, optical)"),
        Line2D([0], [0], color=TEXT_2, linewidth=1, label="Study area (29 municipalities, IGN)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.055))
    fig.text(0.01, 0.008, textwrap.fill(credits, 230), fontsize=6.5, color=TEXT_2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.17, wspace=0.04)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


# --- Part 2 -----------------------------------------------------------------------------------------

CATASTRO_YELLOW = "#ffd23f"
MODEL_MATCH = "#00e0b0"
MODEL_MISS = "#ec4647"


def phase2_map(
    out_png: Path,
    rgb: np.ndarray,
    bounds,
    flood: list,
    catastro: gpd.GeoDataFrame,
    model: gpd.GeoDataFrame,
    zoom: tuple[float, float, float, float],
    titles: dict,
    credits: str,
) -> Path:
    """PNOA with the Sentinel-1 flood extent, Catastro footprints and model buildings; full box and a zoom."""
    west, south, east, north = bounds
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.2))
    flood_gs = gpd.GeoSeries(flood, crs=catastro.crs) if flood else None
    for ax, title in zip(axes, (titles["full"], titles["zoom"]), strict=True):
        ax.imshow(rgb, extent=(west, east, south, north), interpolation="bilinear")
        if flood_gs is not None:
            flood_gs.plot(ax=ax, facecolor=FLOOD_BLUE, edgecolor="none", alpha=0.45)
        catastro.boundary.plot(ax=ax, color=CATASTRO_YELLOW, linewidth=0.7)
        model[~model["matched"]].boundary.plot(ax=ax, color=MODEL_MISS, linewidth=1.3)
        model[model["matched"]].boundary.plot(ax=ax, color=MODEL_MATCH, linewidth=1.3)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_aspect("equal")
    axes[0].set_xlim(west, east)
    axes[0].set_ylim(south, north)
    zx0, zy0, zx1, zy1 = zoom
    axes[0].add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, edgecolor="white", linewidth=1.4))
    axes[1].set_xlim(zx0, zx1)
    axes[1].set_ylim(zy0, zy1)
    for ax, (x0, y0, length, label) in (
        (axes[0], (west + 40, south + 40, 200, "200 m")),
        (axes[1], (zx0 + 15, zy0 + 15, 50, "50 m")),
    ):
        ax.plot([x0, x0 + length], [y0, y0], color="white", linewidth=3)
        ax.text(x0 + length / 2, y0 + (length / 12), label, ha="center", fontsize=8, color="white")
    handles = [
        Patch(facecolor=FLOOD_BLUE, alpha=0.45, label="Flood extent, Sentinel-1A 31 Oct 2024 18:02 UTC"),
        Line2D([0], [0], color=CATASTRO_YELLOW, linewidth=1.5, label="Catastro building footprint (reference)"),
        Line2D([0], [0], color=MODEL_MATCH, linewidth=1.5, label="Model building, matches Catastro (IoU >= 0.5)"),
        Line2D([0], [0], color=MODEL_MISS, linewidth=1.5, label="Model building, no match"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.04))
    fig.text(0.01, 0.008, textwrap.fill(credits, 200), fontsize=6.5, color=TEXT_2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.11, wspace=0.03)
    # The aerial photo compresses badly as PNG (about 2.8 MB), so this figure is saved as a JPEG.
    fig.savefig(out_png, dpi=120, pil_kwargs={"quality": 90, "optimize": True})
    plt.close(fig)
    return out_png


CEMS_LINE = "#d1006c"


def buildings_panels(out_path: Path, panels: list[dict], credits: str) -> Path:
    """Orthophoto panels with buildings. Each panel: rgb, bounds, view (x0, y0, x1, y1), title, catastro, model,
    and optionally s1 (polygons, filled), cems (polygons, outlined), bar_m (scale bar length), zoom_box."""
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 7.4))
    for ax, p in zip(np.atleast_1d(axes), panels, strict=True):
        w, s, e, n = p["bounds"]
        ax.imshow(p["rgb"], extent=(w, e, s, n), interpolation="bilinear")
        crs = p["catastro"].crs
        if p.get("s1"):
            gpd.GeoSeries(p["s1"], crs=crs).plot(ax=ax, facecolor=FLOOD_BLUE, edgecolor="none", alpha=0.45)
        if p.get("cems"):
            gpd.GeoSeries(p["cems"], crs=crs).boundary.plot(ax=ax, color=CEMS_LINE, linewidth=1.1)
        p["catastro"].boundary.plot(ax=ax, color=CATASTRO_YELLOW, linewidth=0.7)
        m = p["model"]
        if len(m):
            m[~m["matched"]].boundary.plot(ax=ax, color=MODEL_MISS, linewidth=1.2)
            m[m["matched"]].boundary.plot(ax=ax, color=MODEL_MATCH, linewidth=1.2)
        x0, y0, x1, y1 = p["view"]
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        if p.get("zoom_box"):
            zx0, zy0, zx1, zy1 = p["zoom_box"]
            ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, edgecolor="white", linewidth=1.4))
        bar = p.get("bar_m", 200)
        bx, by = x0 + (x1 - x0) * 0.03, y0 + (y1 - y0) * 0.03
        ax.plot([bx, bx + bar], [by, by], color="white", linewidth=3)
        ax.text(bx + bar / 2, by + (y1 - y0) * 0.012, f"{bar:g} m", ha="center", fontsize=8, color="white")
        ax.set_title(p["title"], fontsize=9.5, color=TEXT, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_aspect("equal")
    handles = [
        Patch(facecolor=FLOOD_BLUE, alpha=0.45, label="Flood extent, Sentinel-1A 31 Oct 2024 18:02 UTC"),
        Line2D([0], [0], color=CEMS_LINE, linewidth=1.5, label="CEMS 'Flooded area' or 'Flood trace' (30-31 Oct)"),
        Line2D([0], [0], color=CATASTRO_YELLOW, linewidth=1.5, label="Catastro building footprint (reference)"),
        Line2D([0], [0], color=MODEL_MATCH, linewidth=1.5, label="Model building, matches Catastro (IoU >= 0.5)"),
        Line2D([0], [0], color=MODEL_MISS, linewidth=1.5, label="Model building, no match"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.045))
    fig.text(0.01, 0.008, textwrap.fill(credits, 230), fontsize=6.5, color=TEXT_2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.14, wspace=0.03)
    fig.savefig(out_path, dpi=110, pil_kwargs={"quality": 90, "optimize": True})
    plt.close(fig)
    return out_path


# --- Recession series --------------------------------------------------------------------------------------

NO_DATA_GREY = "#c9ced2"


def recession_small_multiples(out_png: Path, grid, panels: list[dict], area: gpd.GeoDataFrame, credits: str, f: int = 6) -> Path:
    """One panel per pass: flood classes over a light base, no-data hatched. panels: classes, title."""
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 5.6 * nrow))
    axes = np.atleast_1d(axes).ravel()
    ext = _extent(grid, h=(grid.height // f) * f, w=(grid.width // f) * f)
    for ax, p in zip(axes, panels, strict=False):
        cls = p["classes"]
        small = block_mode(cls, f)
        h, w = small.shape
        nodata = (cls[: h * f, : w * f].reshape(h, f, w, f) == D.NO_DATA).mean(axis=(1, 3)) > 0.5
        base = np.full((h, w, 4), 0.0, dtype=np.float32)
        base[..., :3] = 0.93
        base[..., 3] = 1.0
        base[nodata, :3] = matplotlib.colors.to_rgb(NO_DATA_GREY)
        ax.imshow(base, extent=ext, interpolation="nearest")
        ax.imshow(class_rgba(small), extent=ext, interpolation="nearest")
        area.boundary.plot(ax=ax, color=TEXT_2, linewidth=0.6)
        ax.set_title(p["title"], fontsize=9.5, color=TEXT, loc="left")
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_aspect("equal")
    for ax in axes[len(panels) :]:
        ax.axis("off")
    handles = [
        Patch(facecolor=FLOOD_BLUE, label="Flood extent, outside rice paddies"),
        Patch(facecolor=FLOOD_PADDY_AQUA, label="Flood extent in rice paddies (not seen in 2023)"),
        Patch(facecolor=SEASONAL_ORANGE, label="Paddy water also seen in 2023 (seasonal, left out)"),
        Patch(facecolor=PERMANENT_GREY, label="Permanent water (masked)"),
        Patch(facecolor=NO_DATA_GREY, label="Not covered by this pass"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.035))
    fig.text(0.01, 0.006, textwrap.fill(credits, 200), fontsize=6.5, color=TEXT_2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.11, wspace=0.03, hspace=0.12)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


def recession_lines(out_png: Path, table, onset, facets: list[tuple[str, str]], credits: str) -> Path:
    """Flooded area per pass, one facet per stratum (own y scale). Hollow markers: passes covering part of the area."""
    import matplotlib.dates as mdates
    import pandas as pd

    fig, axes = plt.subplots(1, len(facets), figsize=(4.2 * len(facets), 4.4), sharex=True)
    t = table.copy()
    t["time"] = pd.to_datetime(t["post_utc"])
    for ax, (stratum, title) in zip(np.atleast_1d(axes), facets, strict=True):
        d = t[t["stratum"] == stratum].sort_values("time")
        ax.plot(d["time"], d["flood_ha"], color=FLOOD_BLUE, linewidth=2, zorder=2)
        full = d["observed_share"] >= 0.95
        ax.scatter(d.loc[full, "time"], d.loc[full, "flood_ha"], s=46, color=FLOOD_BLUE, zorder=3)
        ax.scatter(
            d.loc[~full, "time"], d.loc[~full, "flood_ha"], s=46, facecolor="white", edgecolor=FLOOD_BLUE, linewidth=1.8, zorder=3
        )
        prev_t, below = None, False
        for _, r in d.iterrows():
            close = prev_t is not None and (r["time"] - prev_t) <= pd.Timedelta(days=2)
            below = (not below) if close else False
            if r["observed_share"] >= 0.95:
                label = f"{r['flood_ha']:,.0f}"
            else:
                label = f"{r['flood_ha']:,.0f}\n({r['observed_share']:.0%})"
            ax.annotate(
                label,
                (r["time"], r["flood_ha"]),
                textcoords="offset points",
                xytext=(0, -14 if below else 9),
                ha="center",
                fontsize=7.5,
                color=TEXT,
            )
            prev_t = r["time"]
        ax.axvline(onset, color=TEXT_2, linestyle=":", linewidth=1)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_ylim(0, max(d["flood_ha"].max() * 1.3, 1))
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bbbbbb")
        ax.tick_params(colors=TEXT_2, labelsize=8)
        ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    np.atleast_1d(axes)[0].set_ylabel("flooded area, ha", color=TEXT_2, fontsize=9)
    handles = [Line2D([0], [0], marker="o", color=FLOOD_BLUE, linewidth=0, markersize=7, label="flooded area at each pass")]
    if (t["observed_share"] < 0.95).any():
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color=FLOOD_BLUE,
                markerfacecolor="white",
                linewidth=0,
                markersize=7,
                label="pass covers part of the area (share in brackets; area is for that part)",
            )
        )
    handles.append(Line2D([0], [0], color=TEXT_2, linestyle=":", label="event began, 29 Oct 14:30 UTC"))

    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.06))
    fig.text(0.01, 0.006, textwrap.fill(credits, 220), fontsize=6.5, color=TEXT_2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.9, bottom=0.26, wspace=0.25)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png
