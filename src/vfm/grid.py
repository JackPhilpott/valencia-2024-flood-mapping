"""The 10 m analysis grid (EPSG:25830) and its tiles. Pure functions, no I/O."""

from __future__ import annotations

import math
from dataclasses import dataclass

from affine import Affine


@dataclass(frozen=True)
class Grid:
    west: float
    north: float
    width: int
    height: int
    cell: float
    crs: str

    @property
    def transform(self) -> Affine:
        return Affine(self.cell, 0.0, self.west, 0.0, -self.cell, self.north)

    @property
    def east(self) -> float:
        return self.west + self.width * self.cell

    @property
    def south(self) -> float:
        return self.north - self.height * self.cell

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (self.west, self.south, self.east, self.north)

    def ee_grid(self) -> dict:
        """The grid as an Earth Engine computePixels 'grid' dictionary."""
        return {
            "dimensions": {"width": self.width, "height": self.height},
            "affineTransform": {
                "scaleX": self.cell,
                "shearX": 0,
                "translateX": self.west,
                "shearY": 0,
                "scaleY": -self.cell,
                "translateY": self.north,
            },
            "crsCode": self.crs,
        }

    def window(self, row: int, col: int, height: int, width: int) -> Grid:
        return Grid(
            west=self.west + col * self.cell,
            north=self.north - row * self.cell,
            width=width,
            height=height,
            cell=self.cell,
            crs=self.crs,
        )


def grid_for_bounds(bounds: tuple[float, float, float, float], cell: float, crs: str, margin: float = 0.0) -> Grid:
    """Smallest grid aligned to multiples of `cell` that covers bounds (west, south, east, north) plus margin."""
    west, south, east, north = bounds
    west = math.floor((west - margin) / cell) * cell
    south = math.floor((south - margin) / cell) * cell
    east = math.ceil((east + margin) / cell) * cell
    north = math.ceil((north + margin) / cell) * cell
    return Grid(
        west=west,
        north=north,
        width=round((east - west) / cell),
        height=round((north - south) / cell),
        cell=cell,
        crs=crs,
    )


def tiles(grid: Grid, size: int) -> list[tuple[int, int, Grid]]:
    """(row offset, col offset, sub-grid) for size x size tiles; edge tiles are smaller."""
    out = []
    for row in range(0, grid.height, size):
        for col in range(0, grid.width, size):
            h = min(size, grid.height - row)
            w = min(size, grid.width - col)
            out.append((row, col, grid.window(row, col, h, w)))
    return out
