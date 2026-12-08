"""Render the paper's primary table from an experiment summary."""
import argparse
import json
from pathlib import Path

LABELS = {
    "sparse": "Sparse, spatial (proposed)", "dense": "Dense minor PCA",
    "fixed": "Fixed contrast", "median": "Normal median template",
    "sparse2": "Sparse, two pixels",
}


def render(summary):
    methods = summary["methods"]
    rows = [
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Method & Tiny hits & False alarms & Pixel AP (\%) & CPU (ms) \\",
        r"\midrule",
    ]
    for key, label in LABELS.items():
        row = methods[key]
        rows.append(
            f"{label} & {row['tiny_hits']}/{row['tiny_regions']} & "
            f"{row['normal_false_alarms']}/{row['normal_test']} & "
            f"{100 * row['pixel_ap_binned']:.2f} & {row['score_ms_p50_p95'][0]:.2f} "
            + r"\\"
        )
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(json.loads(args.summary.read_text())), encoding="utf-8")
