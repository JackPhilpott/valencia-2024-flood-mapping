"""Part 4: decision-ready products in a neutral style. Portfolio demonstrations, not official products."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts: text stays selectable in the PDF
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrow, Patch, Rectangle  # noqa: E402

from vfm import detect as D  # noqa: E402
from vfm.figures import FLOOD_BLUE, FLOOD_PADDY_AQUA, PERMANENT_GREY, SEASONAL_ORANGE, TEXT, TEXT_2, block_mode, class_rgba  # noqa: E402

DISCLAIMER = "Portfolio demonstration, not an official product"
BUILT_UP_GREY = "#8c8c8c"
CEMS_LINE = "#111111"
BOUNDARY = "#555555"
PAPER = "#ffffff"
PANEL = "#f4f4f4"

NATURAL_EARTH_URL = "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip"


def fetch_natural_earth(cache: Path) -> Path:
    """Natural Earth 1:50m admin-0 countries (public domain), for the locator inset."""
    import requests

    out = cache / "naturalearth" / "ne_50m_admin_0_countries.zip"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(NATURAL_EARTH_URL, timeout=300, headers={"User-Agent": "valencia-2024-flood-mapping script"})
        r.raise_for_status()
        out.write_bytes(r.content)
    return out


def built_up_rgba(stratum: np.ndarray, f: int) -> np.ndarray:
    """Built-up share per f x f block as a grey layer (alpha = share)."""
    h, w = (stratum.shape[0] // f) * f, (stratum.shape[1] // f) * f
    share = (stratum[:h, :w] == D.BUILT_UP).reshape(h // f, f, w // f, f).mean(axis=(1, 3))
    out = np.zeros((*share.shape, 4), dtype=np.float32)
    out[..., :3] = matplotlib.colors.to_rgb(BUILT_UP_GREY)
    out[..., 3] = np.clip(share * 0.9, 0, 0.9)
    return out


def _box(ax, x, y, w, h, title, lines, fontsize=7.2, title_size=8.2):
    """A text panel in figure coordinates (x, y lower-left; w, h), with a title and wrapped lines."""
    import textwrap

    ax.add_patch(Rectangle((x, y), w, h, transform=ax.transAxes, facecolor=PANEL, edgecolor="none"))
    ax.text(x + 0.008, y + h - 0.012, title, transform=ax.transAxes, fontsize=title_size, fontweight="bold", va="top", color=TEXT)
    body = []
    for line in lines:
        body.extend(textwrap.wrap(line, width=max(20, int(w * 11.69 * 72 / (fontsize * 0.52)))) or [""])
    ax.text(
        x + 0.008,
        y + h - 0.04,
        "\n".join(body),
        transform=ax.transAxes,
        fontsize=fontsize,
        va="top",
        color=TEXT,
        linespacing=1.25,
    )


def map_sheet(
    out_pdf: Path,
    grid,
    classes: np.ndarray,
    stratum: np.ndarray,
    area: gpd.GeoDataFrame,
    municipalities: gpd.GeoDataFrame,
    cems: gpd.GeoDataFrame,
    countries: gpd.GeoDataFrame,
    meta: dict,
    f: int = 2,
) -> list[Path]:
    """A4 landscape map sheet: main map, legend, locator, timing, sources, limitations. Returns [pdf, png]."""
    fig = plt.figure(figsize=(11.69, 8.27), facecolor=PAPER)
    # Title band.
    fig.text(0.02, 0.965, meta["title"], fontsize=13.5, fontweight="bold", color=TEXT, va="center")
    fig.text(0.02, 0.937, meta["subtitle"], fontsize=9, color=TEXT_2, va="center")
    fig.text(
        0.98,
        0.965,
        DISCLAIMER.upper(),
        fontsize=8.5,
        fontweight="bold",
        color="#8a1c1c",
        ha="right",
        va="center",
        bbox={"boxstyle": "square,pad=0.35", "facecolor": "#fdecec", "edgecolor": "#8a1c1c", "linewidth": 0.8},
    )

    # Main map.
    ax = fig.add_axes([0.02, 0.06, 0.60, 0.855])
    ax.set_facecolor("#fbfbfb")
    west, south, east, north = area.total_bounds
    pad = 800
    ext = (grid.west, grid.west + (grid.width // f) * f * grid.cell, grid.north - (grid.height // f) * f * grid.cell, grid.north)
    ax.imshow(built_up_rgba(stratum, f), extent=ext, interpolation="nearest", zorder=1)
    ax.imshow(class_rgba(block_mode(classes, f)), extent=ext, interpolation="nearest", zorder=2)
    municipalities.boundary.plot(ax=ax, color=BOUNDARY, linewidth=0.3, alpha=0.7, zorder=3)
    area.boundary.plot(ax=ax, color=BOUNDARY, linewidth=1.0, zorder=4)
    cems.boundary.plot(ax=ax, color=CEMS_LINE, linewidth=0.45, zorder=5)
    for _, r in municipalities.iterrows():
        if r["name"] in meta["labels"]:
            c = r.geometry.representative_point()
            ax.annotate(
                r["name"],
                (c.x, c.y),
                fontsize=6.8,
                color=TEXT,
                ha="center",
                va="center",
                zorder=6,
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.7},
            )
    ax.set_xlim(west - pad, east + pad)
    ax.set_ylim(south - pad, north + pad)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_edgecolor("#999999")
    # Scale bar and north arrow (data coordinates).
    x0, y0 = west - pad + 1500, south - pad + 1800
    for i, (a, b) in enumerate([(0, 2500), (2500, 5000), (5000, 10000)]):
        ax.add_patch(
            Rectangle(
                (x0 + a, y0), b - a, 350, facecolor=TEXT if i % 2 == 0 else "white", edgecolor=TEXT, linewidth=0.6, zorder=7
            )
        )
    for d, lab in ((0, "0"), (5000, "5"), (10000, "10 km")):
        ax.text(x0 + d, y0 + 600, lab, fontsize=7, ha="center", color=TEXT, zorder=7)
    xn, yn = east + pad - 1800, north + pad - 4500
    ax.add_patch(FancyArrow(xn, yn, 0, 2600, width=260, head_width=900, head_length=1000, color=TEXT, zorder=7))
    ax.text(xn, yn + 4200, "N", fontsize=9, ha="center", color=TEXT, fontweight="bold", zorder=7)

    # Right column panels.
    px, pw = 0.64, 0.34
    # Legend.
    legend_ax = fig.add_axes([px, 0.735, pw, 0.18])
    legend_ax.axis("off")
    legend_ax.add_patch(Rectangle((0, 0), 1, 1, transform=legend_ax.transAxes, facecolor=PANEL, edgecolor="none"))
    handles = [
        Patch(facecolor=FLOOD_BLUE, label="Flood extent at image time, outside rice paddies"),
        Patch(facecolor=FLOOD_PADDY_AQUA, label="Flood extent in rice paddies (not present at the same date in 2023)"),
        Patch(facecolor=SEASONAL_ORANGE, label="Paddy water also present in 2023: seasonal, not counted"),
        Patch(facecolor=PERMANENT_GREY, label="Permanent water (masked)"),
        Patch(facecolor=BUILT_UP_GREY, alpha=0.8, label="Built-up land (ESA WorldCover 2021)"),
        Line2D([0], [0], color=CEMS_LINE, linewidth=1, label="Copernicus EMS EMSR773 'Flooded area', optical, 31 Oct morning"),
        Line2D([0], [0], color=BOUNDARY, linewidth=1.2, label="Study area and municipal boundaries (IGN)"),
    ]
    legend_ax.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        fontsize=7.2,
        title="Legend",
        title_fontsize=8.2,
        alignment="left",
        borderaxespad=0.6,
        handlelength=1.6,
    )

    # Locator inset.
    loc = fig.add_axes([0.035, 0.70, 0.17, 0.205])
    loc.set_facecolor("#dbe9f4")
    countries.plot(ax=loc, facecolor="#f0ede6", edgecolor="#b5b5b5", linewidth=0.4)
    spain = countries[countries["ADMIN"] == "Spain"]
    spain.plot(ax=loc, facecolor="#e2ded3", edgecolor="#8a8a8a", linewidth=0.5)
    bx = gpd.GeoSeries([shapely.box(west, south, east, north)], crs=area.crs).to_crs(4326).iloc[0]
    bw, bs, be, bn = bx.bounds
    loc.add_patch(Rectangle((bw, bs), be - bw, bn - bs, facecolor="#d1006c", edgecolor="#d1006c", linewidth=1.2, alpha=0.9))
    loc.annotate("Study area", ((bw + be) / 2, bn + 0.35), fontsize=6.5, ha="center", color="#8a1c1c")
    loc.text(-3.7, 40.4, "Madrid", fontsize=6, color=TEXT_2, ha="center")
    loc.plot([-3.7], [40.42], marker="o", markersize=2, color=TEXT_2)
    loc.set_xlim(-9.8, 4.5)
    loc.set_ylim(35.6, 44.0)
    loc.set_xticks([])
    loc.set_yticks([])
    loc.set_xlabel("")
    loc.set_ylabel("")
    loc.set_title("Location", fontsize=8, fontweight="bold", loc="left", color=TEXT)
    for s in loc.spines.values():
        s.set_edgecolor("#999999")

    # Text panels.
    tx = fig.add_axes([0, 0, 1, 1])
    tx.axis("off")
    _box(tx, px, 0.47, pw, 0.255, "Imagery and timing", meta["timing"], fontsize=6.8)
    _box(tx, px, 0.265, pw, 0.195, "Sources and licences", meta["sources"], fontsize=6.4)
    _box(tx, px, 0.06, pw, 0.195, "Limitations", meta["limitations"], fontsize=6.8)

    fig.text(0.02, 0.03, f"{meta['footer']} Sheet produced {meta['produced']}.", fontsize=7, color=TEXT_2, va="center")
    fig.text(0.98, 0.012, DISCLAIMER, fontsize=7, color="#8a1c1c", ha="right", va="center")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", dpi=200)
    png = out_pdf.with_suffix(".png")
    fig.savefig(png, dpi=110)
    plt.close(fig)
    return [out_pdf, png]


def produced_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d")
