"""Settings: config.yml for the method, EE_PROJECT (environment or a git-ignored .env) for Earth Engine."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

# The config sections that hold the Part 1 decision rules. Their hash is recorded before validation.
PREREGISTERED_SECTIONS = ("sentinel1", "detection", "strata", "rice_rule", "validation")
# Part 2, second round: the calibration rules (and the first-round settings they reuse).
PART2_SECTIONS = ("phase2", "phase2_calibration")


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "config.yml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_env_file(text: str) -> dict[str, str]:
    """KEY=value lines from a .env file; blank lines, comments and surrounding quotes are ignored."""
    values = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        values[key] = value.strip().strip("'\"")
    return values


def ee_project() -> str:
    """The Google Cloud project registered for Earth Engine: EE_PROJECT, else EE_PROJECT in ROOT/.env."""
    project = os.environ.get("EE_PROJECT", "").strip()
    env_file = ROOT / ".env"
    if not project and env_file.exists():
        project = parse_env_file(env_file.read_text(encoding="utf-8")).get("EE_PROJECT", "")
    if not project:
        raise SystemExit(
            "EE_PROJECT is not set. Put EE_PROJECT=<your-cloud-project> in a .env file at the repo root "
            "(it is git-ignored) or set it in the environment."
        )
    return project


def init_earth_engine():
    import ee

    ee.Initialize(project=ee_project())
    return ee


def rules_hash(cfg: dict, sections: tuple[str, ...] = PREREGISTERED_SECTIONS) -> str:
    """SHA-256 of the pre-registered config sections, in a canonical JSON form."""
    subset = {k: cfg[k] for k in sections}
    blob = json.dumps(subset, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def path(cfg: dict, key: str) -> Path:
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p
