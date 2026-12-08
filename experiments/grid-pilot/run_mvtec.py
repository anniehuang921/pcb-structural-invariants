"""Evaluate a single MVTec AD category with an immutable output directory."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import binomtest

from model import build_model, diagnostics, fit_statistics, score

METHODS = (
    "sparse", "dense", "fixed", "median", "sparse_global", "dense_global",
    "sparse2", "no_center", "no_coverage", "unconstrained",
)
SEED = 20261205
BINS = np.r_[0, np.geomspace(1e-5, 1024, 8192), np.inf]


def image_bytes(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def read_image(path):
    return image_bytes(path).astype(np.float32) / 255


def decoded_hash(path):
    image = image_bytes(path)
    digest = hashlib.sha256()
    digest.update(str(image.shape).encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def rank_threshold(maxima, alpha=0.05):
    n = len(maxima)
    rank = math.ceil((n + 1) * (1 - alpha))
    if rank > n:
        raise ValueError(f"{n} calibration images cannot yield finite threshold at alpha={alpha}")
    return float(np.sort(maxima)[rank - 1]), rank


def split(category):
    normal = sorted((category / "train" / "good").glob("*.png"))
    test = sorted(category.glob("test/*/*.png"))
    if len(normal) < 40 or not test or not any(p.parent.name == "good" for p in test):
        raise ValueError("Need normal train and both official test strata")
    n_fit = int(0.6 * len(normal))
    n_cal = max(19, round(0.2 * len(normal)))
    normal = np.random.default_rng(SEED).permutation(normal).tolist()
    roles = {
        "fit": normal[:n_fit], "validation": normal[n_fit:-n_cal],
        "calibration": normal[-n_cal:], "test": test,
    }
    if not roles["validation"]:
        raise ValueError("Normal validation set is empty")
    manifest = []
    known = {}
    for role, paths in roles.items():
        for path in paths:
            digest = decoded_hash(path)
            if digest in known:
                raise ValueError(f"Duplicate decoded image: {known[digest]}, {path}")
            known[digest] = path
            manifest.append({"role": role, "path": str(path.relative_to(category)), "decoded_sha256": digest})
    return roles, manifest


def read_mask(category, path, shape):
    if path.parent.name == "good":
        return np.zeros(shape, dtype=bool)
    mask_path = category / "ground_truth" / path.parent.name / f"{path.stem}_mask.png"
    mask = image_bytes(mask_path) > 0
    if mask.shape != shape or not mask.any():
        raise ValueError(f"Empty or misaligned abnormal mask: {mask_path}")
    return mask


def component_stats(mask, hits):
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    original = np.bincount(labels.ravel(), minlength=count + 1)
    inner = labels[1:-1, 1:-1]
    evaluated = np.bincount(inner.ravel(), minlength=count + 1)
    detected = np.bincount(inner[hits], minlength=count + 1)
    return [
        {"id": i, "area": int(original[i]), "roi_area": int(evaluated[i]),
         "hit_pixels": int(detected[i]),
         "hit": bool(evaluated[i] and 10 * detected[i] >= evaluated[i])}
        for i in range(1, count + 1)
    ]


def binned_ap(positive, total):
    positives = positive[::-1].cumsum()
    all_pixels = total[::-1].cumsum()
    precision = np.divide(positives, all_pixels, out=np.zeros(len(total)), where=all_pixels > 0)
    if not positives[-1]:
        return None
    return float(np.sum(precision * positive[::-1]) / positives[-1])


def bootstrap(first, second, seed=SEED):
    # One row per image, columns are detected tiny regions and number of tiny regions.
    if not len(first) or first[:, 1].sum() == 0:
        return None
    sampled = np.random.default_rng(seed).integers(0, len(first), (2000, len(first)))
    a, b = first[sampled].sum(1), second[sampled].sum(1)
    valid = a[:, 1] > 0
    delta = (a[valid, 0] - b[valid, 0]) / a[valid, 1]
    return [float(x) for x in np.quantile(delta, [0.025, 0.975])]


def run(category, output, methods, keep_maps):
    roles, manifest = split(category)
    output.mkdir(parents=True)
    (output / "split.json").write_text(json.dumps(manifest, indent=2))
    all_started = time.perf_counter()
    fit_started = time.perf_counter()
    stats = fit_statistics(map(read_image, roles["fit"]), 4, SEED)
    fit_shared_seconds = time.perf_counter() - fit_started
    summary = {
        "category": category.name, "n": {role: len(paths) for role, paths in roles.items()},
        "seed": SEED, "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "common_statistics_seconds": fit_shared_seconds, "methods": {},
    }
    paired = {}
    for method in methods:
        fit_started = time.perf_counter()
        if method == "median":
            median = np.median(np.stack(list(map(image_bytes, roles["fit"]))), axis=0).astype(np.float32) / 255
            if median.shape != stats[0]:
                raise ValueError("Median uses incompatible image geometry")

            def evaluate(image):
                if image.shape != median.shape:
                    raise ValueError("Median geometry differs from test image")
                return np.abs(image[1:-1, 1:-1] - median[1:-1, 1:-1])

            np.save(output / "median.npy", median)
        else:
            fitted = build_model(stats, method, 4)
            np.savez(output / f"{method}.npz", shape=fitted["shape"], groups=fitted["groups"],
                     rows=np.stack([row for row, _, _ in fitted["fit"]]),
                     means=np.stack([mean for _, mean, _ in fitted["fit"]]),
                     scales=np.stack([scale for _, _, scale in fitted["fit"]]))
            (output / f"{method}_diagnostics.json").write_text(json.dumps(diagnostics(fitted), indent=2))

            def evaluate(image):
                return score(image, fitted)

        fit_seconds = time.perf_counter() - fit_started
        maxima = [float(evaluate(read_image(path)).max()) for path in roles["calibration"]]
        threshold, rank = rank_threshold(maxima)
        validation = []
        for path in roles["validation"]:
            image = read_image(path)
            field = evaluate(image)
            y, x = np.unravel_index(field.argmax(), field.shape)
            edge = min(y, x, field.shape[0] - 1 - y, field.shape[1] - 1 - x)
            interior = np.s_[1:-1, 1:-1]
            variants = {
                "clean_interior": field[interior],
                "plus_brightness_interior": evaluate(np.clip(image + 5 / 255, 0, 1))[interior],
            }
            for offset in (-1, 1):
                for axis in (0, 1):
                    moved = np.roll(image, offset, axis=axis)
                    variants[f"shift_{axis}_{offset}"] = evaluate(moved)[interior]
            validation.append({
                "path": str(path.relative_to(category)), "peak_edge_distance": int(edge),
                "normal_alarm": bool(field.max() > threshold),
                **{name: bool(values.max() > threshold) for name, values in variants.items()},
            })
        (output / f"{method}_validation.json").write_text(json.dumps(validation, indent=2))

        positive = np.zeros(len(BINS), dtype=np.int64)
        total = positive.copy()
        normal, latencies, test_rows, components = [], [], [], []
        image_tiny = []
        for path in roles["test"]:
            image = read_image(path)
            mask = read_mask(category, path, image.shape)
            started = time.perf_counter()
            field = evaluate(image)
            latencies.append(time.perf_counter() - started)
            hits = field > threshold
            found = component_stats(mask, hits)
            tiny = [region for region in found if region["roi_area"] and region["area"] <= 256]
            image_tiny.append((sum(region["hit"] for region in tiny), len(tiny)))
            relative = str(path.relative_to(category))
            alarm = bool(hits.any())
            if path.parent.name == "good":
                normal.append(alarm)
            test_rows.append({"path": relative, "score": float(field.max()), "alarm": alarm,
                              "tiny_hit": image_tiny[-1][0], "tiny_total": image_tiny[-1][1]})
            components.extend({"path": relative, **region} for region in found)
            inner_mask = mask[1:-1, 1:-1]
            bins = np.searchsorted(BINS, field, side="right") - 1
            total += np.bincount(bins.ravel(), minlength=len(BINS))
            positive += np.bincount(bins[inner_mask], minlength=len(BINS))
            if keep_maps:
                map_path = output / "maps" / method / path.parent.name / f"{path.stem}.npz"
                map_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(map_path, score=field)

        low, high = binomtest(sum(normal), len(normal)).proportion_ci(method="exact")
        strata = {}
        lower = 0
        for upper in (16, 64, 256, math.inf):
            records = [p for p in components if p["roi_area"] and lower < p["area"] <= upper]
            strata[f"{lower + 1}-{upper}"] = {"hits": sum(p["hit"] for p in records), "total": len(records)}
            lower = upper
        paired[method] = np.asarray(image_tiny)
        entry = {
            "threshold": threshold, "calibration_rank": rank, "calibration_maxima": maxima,
            "tiny_hits": int(paired[method][:, 0].sum()), "tiny_regions": int(paired[method][:, 1].sum()),
            "images_with_tiny": int(np.count_nonzero(paired[method][:, 1])),
            "size_strata": strata, "components_outside_roi": sum(p["roi_area"] == 0 for p in components),
            "gt_pixels_outside_roi": sum(p["area"] - p["roi_area"] for p in components),
            "normal_false_alarms": sum(normal), "normal_test": len(normal), "normal_fpr_ci95": [low, high],
            "pixel_ap_binned": binned_ap(positive, total), "positive_pixel_fraction": float(positive.sum() / total.sum()),
            "score_ms_p50_p95": (1000 * np.quantile(latencies, [0.5, 0.95])).tolist(),
            "fit_and_serialize_seconds": fit_seconds,
        }
        for suffix, rows in (("images", test_rows), ("components", components)):
            if rows:
                with (output / f"{method}_{suffix}.csv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
        summary["methods"][method] = entry
        print(method, entry["tiny_hits"], "/", entry["tiny_regions"], "tiny;",
              sum(normal), "/", len(normal), "false alarms", flush=True)

    if {"sparse", "dense"} <= set(paired):
        summary["sparse_minus_dense_recall_ci95"] = bootstrap(paired["sparse"], paired["dense"])
    summary["elapsed_seconds"] = time.perf_counter() - all_started
    (output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--keep-maps", action="store_true")
    args = parser.parse_args()
    run(args.category, args.output, args.methods, args.keep_maps)
