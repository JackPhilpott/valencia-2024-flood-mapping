"""Part 2, fine-tuning experiment (overnight step 3): the WHU UNet++ fine-tuned on rasterised Catastro footprints.

Usage (from the repo root; run Parts 1 and 2 first):
    python scripts/finetune.py boxes     # Pinedo plus two more training boxes by the fixed rule -> outputs/finetune_boxes.json
    python scripts/finetune.py fetch     # PNOA 25 cm and Catastro for the new boxes
    python scripts/finetune.py protocol  # record the protocol hash (once, before training)
    python scripts/finetune.py train     # CPU training with per-epoch checkpoints; stops at the configured deadline
    python scripts/finetune.py test      # score the selected checkpoint once on Sollana; exposure

Catastro footprints are used as training labels under the Catastro INSPIRE licence (own use and transformed
products). Trained weights and every Catastro-derived raster stay in cache/ and are never published.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase2  # noqa: E402

from vfm import settings  # noqa: E402


def out(cfg, name: str) -> Path:
    return settings.path(cfg, "outputs") / name


def ft_dir(cfg) -> Path:
    p = settings.path(cfg, "cache") / "finetune"
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_boxes(cfg):
    """Training boxes: Pinedo (the Part 2 calibration box) plus the next windows by the same rule, each with its
    centre at least 5 km from Sollana and at least two box widths from every box already chosen."""
    import geopandas as gpd
    import numpy as np
    import phase1
    import shapely

    from vfm import detect as D
    from vfm import rasters
    from vfm.boxes import best_mixed_window
    from vfm.pipeline import mapped_orbits, study_mask, work_dir

    grid = phase1.analysis_grid(cfg)
    w = work_dir(cfg)
    cls = rasters.read(w / f"o{mapped_orbits(cfg)[0]['orbit']:03d}_classes.tif")
    stratum = rasters.read(w / "strata.tif")
    p2, ft = cfg["phase2"], cfg["finetune"]
    size, step = int(p2["box_m"] / grid.cell), int(p2["box_step_m"] / grid.cell)

    def centre_rc(bounds):
        west, south, east, north = bounds
        return ((grid.north - (south + north) / 2) / grid.cell, ((west + east) / 2 - grid.west) / grid.cell)

    sollana = phase2.load_box(cfg)["bounds_epsg25830"]
    pinedo = read_json(out(cfg, "phase2_calibration_box.json"))["bounds_epsg25830"]
    boxes = [{"name": "pinedo", "bounds_epsg25830": pinedo, "role": "calibration box of Part 2"}]
    exclusions = [(centre_rc(sollana), ft["min_distance_from_sollana_km"] * 1000 / grid.cell), (centre_rc(pinedo), 2 * size)]
    flood, built, inside = np.isin(cls, D.DETECTED), stratum == D.BUILT_UP, study_mask(cfg, grid)
    for i in range(ft["extra_boxes"]):
        r, c, f, b = best_mixed_window(flood, built, inside, size, step, exclusions=exclusions)
        west, north = grid.west + c * grid.cell, grid.north - r * grid.cell
        bounds = [west, north - p2["box_m"], west + p2["box_m"], north]
        ll = gpd.GeoSeries([shapely.box(*bounds)], crs=grid.crs).to_crs(4326).iloc[0].centroid
        boxes.append(
            {
                "name": f"extra{i + 1}",
                "bounds_epsg25830": bounds,
                "centre_lonlat": [round(ll.x, 5), round(ll.y, 5)],
                "flood_share": round(f, 4),
                "built_up_share": round(b, 4),
                "role": "training box by the fixed rule",
            }
        )
        exclusions.append((centre_rc(bounds), 2 * size))
    out(cfg, "finetune_boxes.json").write_text(json.dumps(boxes, indent=2), encoding="utf-8")
    print(json.dumps(boxes, indent=2))


def cmd_fetch(cfg):
    from vfm.buildings import fetch_catastro, fetch_pnoa, pnoa_flight_month

    boxes = read_json(out(cfg, "finetune_boxes.json"))
    for b in boxes:
        d = ft_dir(cfg) / b["name"]
        d.mkdir(parents=True, exist_ok=True)
        if b["name"] == "pinedo":
            src = phase2.work(cfg) / "calib"
            for f in ("pnoa_025.tif", "catastro_buildings.gpkg"):
                if not (d / f).exists():
                    (d / f).write_bytes((src / f).read_bytes())
            continue
        bounds = b["bounds_epsg25830"]
        if not (d / "pnoa_025.tif").exists():
            fetch_pnoa(cfg, bounds, d / "pnoa_025.tif")
        if not (d / "catastro_buildings.gpkg").exists():
            fetch_catastro(cfg, bounds, d).to_file(d / "catastro_buildings.gpkg", driver="GPKG")
        b["pnoa_flight_year_month"] = pnoa_flight_month(cfg, bounds)
        print(b["name"], b.get("pnoa_flight_year_month"), (d / "pnoa_025.tif").stat().st_size // 1024, "KB")
    out(cfg, "finetune_boxes.json").write_text(json.dumps(boxes, indent=2), encoding="utf-8")


PROTOCOL = {
    "written_utc": "2026-11-28T00:20:00",
    "model": "UNet++ with EfficientNet-B4 encoder, initialised from "
    "giswqs/whu-building-unetplusplus-efficientnet-b4 (Apache-2.0)",
    "resolution_m": 0.3,
    "tile_px": 512,
    "tile_overlap": 0,
    "boxes": "outputs/finetune_boxes.json: Pinedo plus two boxes by the Part 2 window rule, each >= 5 km from Sollana and "
    ">= 2 box widths from the others; Sollana is never used for training or validation",
    "labels": "Catastro INSPIRE building footprints rasterised on the 0.3 m image grid (pixel centre inside = 1); "
    "kept in cache/ and never published",
    "split": "within each box, tiles whose top edge lies in the bottom 25% of the box are validation, the rest training",
    "augmentation": "one of the 8 flips/rotations, drawn at random for each training tile at each epoch",
    "optimiser": "AdamW, lr 1e-4 for decoder and head, 1e-5 for the encoder, weight decay 1e-4; cross-entropy loss; "
    "batch 2 with gradient accumulation 2",
    "epochs": "up to 20; stop after 5 epochs without validation improvement, or at deadline_utc",
    "selection": "the checkpoint with the highest validation pixel IoU of the building class at probability 0.5",
    "deadline_utc": "2026-11-28T06:15:00",
    "test": "Sollana scored once with the selected checkpoint at 0.3 m and probability 0.5 (polygons under 20 m2 dropped): "
    "object F1 at IoU >= 0.5, pixel IoU, and exposure; the off-the-shelf WHU model at the same setting beside it",
    "seed": 0,
    "compute": "CPU only",
}


def protocol_hash() -> str:
    import hashlib

    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode("utf-8")).hexdigest()


def cmd_protocol(cfg):
    from datetime import UTC, datetime

    p = out(cfg, "finetune_protocol.json")
    if p.exists():
        raise SystemExit(f"{p} already exists; it is written once, before training.")
    rec = {"protocol": PROTOCOL, "hash": protocol_hash(), "recorded_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))


def check_protocol(cfg) -> str:
    p = out(cfg, "finetune_protocol.json")
    if not p.exists():
        raise SystemExit("Run `finetune.py protocol` first.")
    h = read_json(p)["hash"]
    if h != protocol_hash():
        raise SystemExit("The protocol in finetune.py changed after it was recorded. Refused.")
    return h


def prepare_boxes(cfg) -> list[dict]:
    """0.3 m images and label rasters for every training box (cached)."""
    from vfm.buildings import resample
    from vfm.finetune import label_raster

    boxes = read_json(out(cfg, "finetune_boxes.json"))
    for b in boxes:
        d = ft_dir(cfg) / b["name"]
        img = d / "pnoa_030.tif"
        if not img.exists():
            resample(d / "pnoa_025.tif", img, PROTOCOL["resolution_m"])
        lab = d / "label_030.tif"
        if not lab.exists():
            label_raster(d / "catastro_buildings.gpkg", img, lab)
        b["image"], b["label"] = str(img), str(lab)
    return boxes


def cmd_train(cfg):
    import csv
    import time
    from datetime import UTC, datetime

    import numpy as np
    import phase2_calibrate as pc
    import rasterio
    import torch
    import torch.nn.functional as F

    from vfm.buildings import build_unetpp
    from vfm.finetune import dihedral, split_rows, tile_grid

    check_protocol(cfg)
    import os

    if os.environ.get("VFM_TORCH_THREADS"):  # compute setting only; not part of the protocol
        torch.set_num_threads(int(os.environ["VFM_TORCH_THREADS"]))
    print(f"torch threads {torch.get_num_threads()}")
    torch.manual_seed(PROTOCOL["seed"])
    rng = np.random.default_rng(PROTOCOL["seed"])
    tile = PROTOCOL["tile_px"]
    deadline = datetime.fromisoformat(PROTOCOL["deadline_utc"]).replace(tzinfo=UTC)
    boxes = prepare_boxes(cfg)
    images, labels, train, val = [], [], [], []
    for i, b in enumerate(boxes):
        with rasterio.open(b["image"]) as src:
            images.append(src.read([1, 2, 3]))
        with rasterio.open(b["label"]) as src:
            labels.append(src.read(1))
        h, w = labels[-1].shape
        tr, va = split_rows(tile_grid(h, w, tile), h, 0.25)
        train += [(i, r, c) for r, c in tr]
        val += [(i, r, c) for r, c in va]
    print(
        f"{len(train)} training tiles, {len(val)} validation tiles, building share {np.mean([lab.mean() for lab in labels]):.3f}"
    )

    def batch(items, augment):
        xs, ys = [], []
        for i, r, c in items:
            x = images[i][:, r : r + tile, c : c + tile]
            y = labels[i][r : r + tile, c : c + tile]
            if augment:
                x, y = dihedral(x, y, int(rng.integers(8)))
            xs.append(x)
            ys.append(y)
        x = torch.from_numpy(np.stack(xs).astype(np.float32) / 255.0)
        y = torch.from_numpy(np.stack(ys).astype(np.int64))
        return x, y

    model = build_unetpp(pc.weights(cfg, "unetpp_whu"))
    enc = {id(p) for p in model.encoder.parameters()}
    others = [p for p in model.parameters() if id(p) not in enc]
    opt = torch.optim.AdamW(
        [{"params": list(model.encoder.parameters()), "lr": 1e-5}, {"params": others, "lr": 1e-4}], weight_decay=1e-4
    )
    ck_last, ck_best = ft_dir(cfg) / "ckpt_last.pt", ft_dir(cfg) / "ckpt_best.pt"
    log_path = out(cfg, "finetune_log.csv")
    start_epoch, best, since_best = 0, -1.0, 0
    if ck_last.exists():
        state = torch.load(ck_last, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_epoch, best, since_best = state["epoch"] + 1, state["best"], state["since_best"]
        print(f"resumed after epoch {state['epoch']}, best val IoU {best:.4f}")
    if not log_path.exists():
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                ["epoch", "train_loss", "val_iou", "train_tiles", "val_tiles", "seconds", "finished_utc", "best"]
            )

    def evaluate():
        model.eval()
        inter = union = 0
        with torch.no_grad():
            for k in range(0, len(val), 2):
                x, y = batch(val[k : k + 2], False)
                prob = torch.softmax(model(x), dim=1)[:, 1].numpy()
                pred, truth = prob >= 0.5, y.numpy() == 1
                inter += int((pred & truth).sum())
                union += int((pred | truth).sum())
        model.train()
        return inter / union if union else 0.0

    stopped = None
    for epoch in range(start_epoch, 20):
        t0 = time.time()
        order = rng.permutation(len(train))
        model.train()
        opt.zero_grad()
        losses = []
        for step, k in enumerate(range(0, len(order), 2)):
            if datetime.now(UTC) >= deadline:
                stopped = f"deadline reached during epoch {epoch} after {step} batches"
                break
            x, y = batch([train[j] for j in order[k : k + 2]], True)
            loss = F.cross_entropy(model(x), y) / 2
            loss.backward()
            losses.append(float(loss) * 2)
            if (step + 1) % 2 == 0:
                opt.step()
                opt.zero_grad()
            if epoch == start_epoch and step == 4:
                per = (time.time() - t0) / 5
                print(f"about {per:.1f} s per batch, {per * len(order) / 2 / 60:.1f} min per epoch")
        if stopped:
            print(stopped)
            break
        val_iou = evaluate()
        improved = val_iou > best
        if improved:
            best, since_best = val_iou, 0
            torch.save(model.state_dict(), ck_best)
        else:
            since_best += 1
        torch.save(
            {"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "best": best, "since_best": since_best},
            ck_last,
        )
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    epoch,
                    round(float(np.mean(losses)), 4),
                    round(val_iou, 4),
                    len(train),
                    len(val),
                    round(time.time() - t0),
                    datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    improved,
                ]
            )
        print(
            f"epoch {epoch}: loss {np.mean(losses):.4f}, val IoU {val_iou:.4f}{' (best)' if improved else ''}, "
            f"{(time.time() - t0) / 60:.1f} min"
        )
        if since_best >= 5:
            stopped = f"no improvement for 5 epochs after epoch {epoch}"
            print(stopped)
            break
    rec = {
        "best_val_iou": best,
        "stopped": stopped or "20 epochs",
        "protocol_hash": protocol_hash(),
        "train_tiles": len(train),
        "val_tiles": len(val),
    }
    out(cfg, "finetune_train.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(rec)


def cmd_test(cfg):
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import rasterio

    from vfm import buildings as B
    from vfm import detect as D
    from vfm.pipeline import mapped_orbits, work_dir

    check_protocol(cfg)
    p2 = cfg["phase2"]
    box = phase2.load_box(cfg)["bounds_epsg25830"]
    tdir = phase2.work(cfg) / "test"
    img = tdir / "pnoa_030.tif"
    cat = phase2.clipped(gpd.read_file(phase2.work(cfg) / "catastro_buildings.gpkg"), box, p2["min_piece_m2"])
    runs = {}
    # Off-the-shelf WHU model at the protocol's setting (probability raster cached by the Part 2 post-hoc step).
    with rasterio.open(tdir / "prob_unetpp_whu_030.tif") as src:
        prob0, transform, crs = src.read(1), src.transform, src.crs
    runs["off-the-shelf WHU UNet++, 0.3 m, 0.5"] = B.mask_polygons(prob0 >= 0.5, transform, crs, 20)
    # Fine-tuned: selected checkpoint.
    prob1, transform, crs = B.unetpp_probability(img, ft_dir(cfg) / "ckpt_best.pt", 512, 256)
    with rasterio.open(
        tdir / "prob_finetuned_030.tif",
        "w",
        driver="GTiff",
        width=prob1.shape[1],
        height=prob1.shape[0],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        compress="deflate",
    ) as dst:
        dst.write(prob1.astype(np.float32), 1)
    runs["fine-tuned on Catastro (Pinedo + 2 boxes), 0.3 m, 0.5"] = B.mask_polygons(prob1 >= 0.5, transform, crs, 20)

    o = mapped_orbits(cfg)[0]
    with rasterio.open(work_dir(cfg) / f"o{o['orbit']:03d}_classes.tif") as r:
        win = rasterio.windows.from_bounds(*box, transform=r.transform)
        s1 = B.flood_polygons(r.read(1, window=win), r.window_transform(win), D.DETECTED)
    extents = {
        "Sentinel-1 flood extent (31 Oct 18:02 UTC)": s1,
        "CEMS 'Flooded area' (Sentinel-2, 31 Oct 10:51 UTC)": list(gpd.read_file(tdir / "cems_standing.gpkg").geometry.values),
        "CEMS 'Flooded area' or 'Flood trace'": list(gpd.read_file(tdir / "cems_any.gpkg").geometry.values),
    }
    scores, rows = {}, []
    for name, polys in runs.items():
        mod = phase2.clipped(polys, box, p2["min_piece_m2"])
        s = B.score_against(mod, cat, box, p2["match_iou"], p2["pnoa_res_m"])
        m = B.match_polygons(list(mod.geometry.values), list(cat.geometry.values), p2["match_iou"])
        mod["matched"] = [i in {a for a, _, _ in m} for i in range(len(mod))]
        mod.to_file(tdir / f"buildings_{'finetuned' if 'fine-tuned' in name else 'whu'}_scored.gpkg", driver="GPKG")
        scores[name] = s
        for ename, ext in extents.items():
            for buf in (0, p2["exposure_buffer_m"]):
                e = B.exposed(mod.geometry, ext, buf)
                rows.append(
                    {
                        "extent": ename,
                        "source": name,
                        "rule": "touches" if buf == 0 else f"within {buf:g} m",
                        "buildings": len(mod),
                        "in_extent": int(e.sum()),
                        "footprint_m2": round(float(mod.area[e].sum()), 1),
                    }
                )
    for ename, ext in extents.items():
        for buf in (0, p2["exposure_buffer_m"]):
            e = B.exposed(cat.geometry, ext, buf)
            rows.append(
                {
                    "extent": ename,
                    "source": "Catastro",
                    "rule": "touches" if buf == 0 else f"within {buf:g} m",
                    "buildings": len(cat),
                    "in_extent": int(e.sum()),
                    "footprint_m2": round(float(cat.area[e].sum()), 1),
                }
            )
    train_rec = read_json(out(cfg, "finetune_train.json")) if out(cfg, "finetune_train.json").exists() else {}
    rec = {"protocol_hash": protocol_hash(), "training": train_rec, "scores": scores}
    out(cfg, "finetune_test.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out(cfg, "finetune_test_exposure.csv"), index=False)
    print(json.dumps(rec, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))


def cmd_readme(cfg):
    """Print the README subsection for the fine-tuning experiment, every number read from the outputs."""
    import pandas as pd

    t = read_json(out(cfg, "finetune_test.json"))
    tr = t["training"]
    log = pd.read_csv(out(cfg, "finetune_log.csv"))
    ex = pd.read_csv(out(cfg, "finetune_test_exposure.csv"))
    boxes = read_json(out(cfg, "finetune_boxes.json"))
    proto = read_json(out(cfg, "finetune_protocol.json"))
    names = list(t["scores"])
    off, ft = t["scores"][names[0]], t["scores"][names[1]]
    best_epoch = int(log.loc[log.val_iou.idxmax(), "epoch"]) if len(log) else None
    minutes = log.seconds.sum() / 60 if len(log) else 0

    def exp_row(extent_key, rule):
        sub = ex[(ex.extent.str.startswith(extent_key)) & (ex.rule == rule)].set_index("source")
        return [int(sub.loc[s, "in_extent"]) for s in ("Catastro", names[0], names[1])]

    rows = [
        ("Buildings found", off["model_buildings"], ft["model_buildings"]),
        ("Matched (IoU ≥ 0.5)", off["matched"], ft["matched"]),
        ("Object precision", f"{off['object_precision']:.3f}", f"{ft['object_precision']:.3f}"),
        ("Object recall", f"{off['object_recall']:.3f}", f"{ft['object_recall']:.3f}"),
        (
            "Object F1",
            f"{off['object_f1']:.3f}" if off["object_f1"] else "0",
            f"{ft['object_f1']:.3f}" if ft["object_f1"] else "0",
        ),
        ("Pixel IoU", f"{off['pixel_iou']:.3f}", f"{ft['pixel_iou']:.3f}"),
        ("Pixel recall", f"{off['pixel_recall']:.3f}", f"{ft['pixel_recall']:.3f}"),
    ]
    table = "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)
    s1 = exp_row("Sentinel-1", "touches")
    c1 = exp_row("CEMS 'Flooded area' (", "touches")
    c2 = exp_row("CEMS 'Flooded area' or", "touches")
    bp = out(cfg, "finetune_val_baseline.json")
    baseline = f"{read_json(bp)['off_the_shelf_val_iou']:.3f}" if bp.exists() else "an unmeasured level"
    extra = ", ".join(
        f"{b['name']} ({b['centre_lonlat'][1]:.3f}° N, {-b['centre_lonlat'][0]:.3f}° W)" for b in boxes if b["name"] != "pinedo"
    )
    md = f"""### Fine-tuning the WHU model on Catastro footprints (added overnight, time-boxed)

The reviewer asked whether local labels would rescue the better pixel model. The protocol was written and hashed
before training ([`outputs/finetune_protocol.json`](outputs/finetune_protocol.json), recorded {proto["recorded_utc"]}):
the WHU UNet++ fine-tuned on CPU on Catastro footprints rasterised at 0.3 m over three boxes at least 5 km from
Sollana (Pinedo and two more by the same window rule: {extra}), {tr["train_tiles"]} training and {tr["val_tiles"]}
validation tiles of 512 px (the bottom quarter of each box held out), flips and rotations, AdamW with cross-entropy,
checkpoints every epoch, the checkpoint with the best validation IoU selected, and **Sollana scored once at the end**.
Catastro is used as labels under its INSPIRE licence (own use and transformed products); the weights and every
Catastro-derived raster stay out of the repository.

Training ran {len(log)} epochs in {minutes:.0f} minutes before the deadline ({tr["stopped"]}); validation IoU of the
building class on the held-out tiles went from {baseline} for the off-the-shelf model to {tr["best_val_iou"]:.3f} at epoch
{best_epoch}
([`outputs/finetune_log.csv`](outputs/finetune_log.csv)). On Sollana, scored once at probability 0.5
([`outputs/finetune_test.json`](outputs/finetune_test.json)):

| Sollana test box, 190 Catastro buildings | Off-the-shelf WHU UNet++ (0.3 m, 0.5) | Fine-tuned (0.3 m, 0.5) |
| :- | -: | -: |
{table}

Buildings touching each flood extent (Catastro / off-the-shelf / fine-tuned): Sentinel-1 extent {s1[0]} / {s1[1]} / {s1[2]};
CEMS standing water {c1[0]} / {c1[1]} / {c1[2]}; CEMS water or trace {c2[0]} / {c2[1]} / {c2[2]}
([`outputs/finetune_test_exposure.csv`](outputs/finetune_test_exposure.csv)).

FINETUNE_VERDICT
"""
    print(md)


COMMANDS = {
    "readme": cmd_readme,
    "boxes": cmd_boxes,
    "fetch": cmd_fetch,
    "protocol": cmd_protocol,
    "train": cmd_train,
    "test": cmd_test,
}


def main(argv: list[str]) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(argv) != 1 or argv[0] not in COMMANDS:
        print(__doc__)
        raise SystemExit(2)
    COMMANDS[argv[0]](settings.load_config())


if __name__ == "__main__":
    main(sys.argv[1:])
