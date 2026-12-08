"""DeepPCB exploratory box protocol with an audited board-level CSV manifest."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from model import build_model, fit_statistics, score
from run_mvtec import SEED, decoded_hash, read_image

METHODS = ("absolute", "xor", "paired_fixed", "paired_sparse", "single_sparse")
STRUCTURE = np.ones((3, 3))


def load_manifest(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    roles, seen = {}, {}
    for row in rows:
        role, group = row["role"], row["group"].strip()
        if role not in {"fit", "test"} or not group:
            raise ValueError("Each row needs a fit/test role and audited board/layout group")
        if roles.setdefault(group, role) != role:
            raise ValueError(f"Group split leakage: {group}")
        for key in ("template",) if role == "fit" else ("template", "image", "annotation"):
            resolved = path.parent / row[key]
            if not row[key] or not resolved.is_file():
                raise ValueError(f"Missing {key}: {resolved}")
            row[key] = resolved
            if key != "annotation":
                digest = decoded_hash(resolved)
                if seen.setdefault(digest, role) != role:
                    raise ValueError(f"Decoded duplicate crosses roles: {resolved}")
    return [r for r in rows if r["role"] == "fit"], [r for r in rows if r["role"] == "test"]


def read_boxes(path, shape, inclusive):
    boxes = []
    dropped = 0
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        x0, y0, x1, y1, kind = map(int, line.replace(",", " ").split())
        x1 += inclusive
        y1 += inclusive
        if x1 <= x0 or y1 <= y0 or not 1 <= kind <= 6:
            raise ValueError(f"Invalid annotation: {path} {line}")
        original_area = (x1 - x0) * (y1 - y0)
        box = max(x0, 1), max(y0, 1), min(x1, shape[1] - 1), min(y1, shape[0] - 1)
        if box[0] < box[2] and box[1] < box[3]:
            boxes.append((box, original_area))
        else:
            dropped += 1
    return boxes, dropped


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    return intersection / ((a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - intersection)


def candidates(field, bound):
    # Merge exact duplicate boxes across a fixed global relative threshold grid.
    found = {}
    for ratio in np.geomspace(1, 1 / 4096, 24):
        labels, count = ndimage.label(field >= bound * ratio, structure=STRUCTURE)
        if not count:
            continue
        maxima = ndimage.maximum(field, labels, np.arange(1, count + 1))
        for index, (ys, xs) in enumerate(ndimage.find_objects(labels)):
            box = (xs.start + 1, ys.start + 1, xs.stop + 1, ys.stop + 1)
            found[box] = max(found.get(box, 0), float(maxima[index]))
    return found


def average_precision(labels, num_gt):
    if not num_gt:
        return None
    if not labels:
        return 0.0
    hits = np.cumsum(labels)
    return float(np.sum(hits / np.arange(1, len(labels) + 1) * labels) / num_gt)


def evaluate(predictions, truth, overlap):
    used = {image: set() for image in truth}
    labels, tiny_hits, false = [], 0, 0
    tiny_count = sum(area <= 256 for boxes in truth.values() for _, area in boxes)
    curve = []
    for confidence, image, prediction in sorted(predictions, key=lambda r: (-r[0], r[1], r[2])):
        free = [(iou(prediction, box), i, area) for i, (box, area) in enumerate(truth[image])
                if i not in used[image]]
        best = max(free, default=(0, -1, 0))
        hit = best[0] > overlap if overlap == 0.33 else best[0] >= overlap
        labels.append(int(hit))
        if hit:
            used[image].add(best[1])
            tiny_hits += best[2] <= 256
        else:
            false += 1
        curve.append({"confidence": confidence, "tiny_hits": tiny_hits,
                      "unmatched_candidates_per_image": false / len(truth)})
    return {"ap": average_precision(labels, sum(map(len, truth.values()))),
            "tiny_count": tiny_count, "tiny_hits_at_end": tiny_hits, "curve": curve}


def run(manifest, output, inclusive):
    fit, test = load_manifest(manifest)
    if len(fit) < 2 or not test:
        raise ValueError("Need fit templates and held-out test pairs")
    statistics = fit_statistics((read_image(row["template"]) for row in fit), 4, SEED)
    models = {name: build_model(statistics, name, 4) for name in ("fixed", "sparse")}
    output.mkdir(parents=True)
    truth, dropped = {}, 0
    predictions = {method: [] for method in METHODS}
    for index, row in enumerate(test):
        image, template = read_image(row["image"]), read_image(row["template"])
        if image.shape != template.shape:
            raise ValueError(f"Invalid pairing: {row['image']}")
        truth[index], excluded = read_boxes(row["annotation"], image.shape, inclusive)
        dropped += excluded
        fields = {
            "absolute": np.abs(image - template)[1:-1, 1:-1],
            "xor": ((image >= 0.5) ^ (template >= 0.5))[1:-1, 1:-1],
            "paired_fixed": score(image, models["fixed"], template),
            "paired_sparse": score(image, models["sparse"], template),
            "single_sparse": score(image, models["sparse"]),
        }
        bounds = {"absolute": 1.0, "xor": 1.0}
        for label, key in (("paired_fixed", "fixed"), ("paired_sparse", "sparse"), ("single_sparse", "sparse")):
            bounds[label] = max(float(np.max(np.abs(rows).sum(1) / scales))
                                for rows, _, scales in models[key]["fit"])
        for method, field in fields.items():
            predictions[method].extend((confidence, index, box) for box, confidence
                                       in candidates(field, bounds[method]).items())
    results = {
        "test_images": [str(row["image"]) for row in test], "gt_boxes_outside_roi": dropped,
        "test_groups": sorted({row["group"] for row in test}), "bbox_ends_inclusive": inclusive,
        "protocol": "Exploratory class-agnostic. Stable tie break. Unmatched candidates are not normal-image FPR.",
        "methods": {method: {str(cutoff): evaluate(records, truth, cutoff) for cutoff in (0.33, 0.5)}
                    for method, records in predictions.items()},
    }
    (output / "summary.json").write_text(json.dumps(results, indent=2))
    with (output / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "confidence", "test_index", "x0", "y0", "x1", "y1"])
        for method, records in predictions.items():
            writer.writerows((method, confidence, index, *box) for confidence, index, box in records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bbox-end", required=True, choices=("inclusive", "exclusive"))
    args = parser.parse_args()
    run(args.manifest, args.output, args.bbox_end == "inclusive")
