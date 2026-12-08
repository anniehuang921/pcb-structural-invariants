"""Normal-only local contrast operators on native grayscale pixels."""

from itertools import combinations
import numpy as np

CENTER = 4
FLOOR = 2 / 255
PATCH = 3
DIM = 9
ROWS = 3


def tiles(shape, groups):
    height, width = (size - 2 for size in shape)
    if min(height, width) < groups:
        raise ValueError("Image is too small for the spatial grid")
    ys = np.linspace(0, height, groups + 1, dtype=int)
    xs = np.linspace(0, width, groups + 1, dtype=int)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        for x0, x1 in zip(xs[:-1], xs[1:]):
            yield slice(y0, y1), slice(x0, x1)


def contrast_bank(budget):
    rules = []
    for support in combinations(range(DIM), 2):
        weights = np.zeros(DIM)
        weights[list(support)] = [1, -1]
        rules.append(weights / np.sqrt(2))
    if budget == 4:
        for first, *rest in combinations(range(DIM), 4):
            for other_positive in rest:
                weights = np.zeros(DIM)
                weights[[first, *rest]] = -0.5
                weights[[first, other_positive]] = 0.5
                rules.append(weights)
    bank = np.asarray(rules)
    bank[bank[:, CENTER] < 0] *= -1
    return bank


def sparse_rows(covariance, budget, center_required, coverage_required):
    bank = contrast_bank(budget)
    variances = np.einsum("ij,jk,ik->i", bank, covariance, bank)
    order = np.argsort(variances, kind="stable")
    selected = []
    covered = np.zeros(DIM, dtype=bool)
    covered[CENTER] = True
    for _ in range(ROWS):
        for index in order:
            row = bank[index]
            support = row != 0
            if center_required and row[CENTER] < 0.5:
                continue
            if coverage_required and not np.any(support & ~covered):
                continue
            if np.linalg.matrix_rank(np.asarray([*selected, row])) != len(selected) + 1:
                continue
            selected.append(row)
            covered |= support
            break
        else:
            raise RuntimeError("Candidate bank cannot satisfy the requested constraints")
    return np.asarray(selected)


def dense_rows(covariance):
    # Deterministic orthonormal basis of the space orthogonal to constant intensity.
    basis, _ = np.linalg.qr(np.eye(DIM)[:, :-1] - np.eye(DIM)[:, [-1]])
    projected = np.einsum("ia,ij,jb->ab", basis, covariance, basis)
    _, eigenvectors = np.linalg.eigh(projected)
    return np.einsum("ia,ar->ri", basis, eigenvectors[:, :ROWS])


def fixed_rows():
    rows = np.zeros((ROWS, DIM))
    rows[:, CENTER] = 1
    rows[np.arange(ROWS), [5, 7, 3]] = -1
    return rows / np.sqrt(2)


def fit_statistics(images, groups, seed, per_tile=128):
    rng = np.random.default_rng(seed)
    samples = [[] for _ in range(groups * groups)]
    shape = None
    for image in images:
        if shape is not None and image.shape != shape:
            raise ValueError("All fit images must use the same geometry")
        shape = image.shape
        patches = np.lib.stride_tricks.sliding_window_view(image, (PATCH, PATCH))
        for index, (ys, xs) in enumerate(tiles(shape, groups)):
            height = ys.stop - ys.start
            width = xs.stop - xs.start
            chosen = rng.choice(height * width, min(per_tile, height * width), replace=False)
            y, x = np.divmod(chosen, width)
            samples[index].append(patches[ys.start + y, xs.start + x].reshape(-1, DIM))
    if shape is None:
        raise ValueError("Empty fit set")
    blocks = [np.concatenate(values) for values in samples]
    pooled = np.concatenate(blocks)
    return shape, blocks, pooled


def build_model(statistics, method, groups):
    shape, blocks, pooled = statistics
    if method.endswith("_global"):
        blocks = [pooled]
        groups = 1
    pooled_cov = np.cov(pooled, rowvar=False)
    fitted = []
    for block in blocks:
        covariance = np.cov(block, rowvar=False)
        regularized = 0.75 * covariance + 0.25 * pooled_cov
        if method.startswith("dense"):
            rows = dense_rows(regularized)
        elif method == "fixed":
            rows = fixed_rows()
        else:
            rows = sparse_rows(
                regularized, 2 if method == "sparse2" else 4,
                method not in {"no_center", "unconstrained"},
                method not in {"no_coverage", "unconstrained"},
            )
        scale = np.maximum(np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", rows, covariance, rows), 0)), FLOOR)
        fitted.append((rows, np.einsum("ri,i->r", rows, block.mean(0)), scale))
    return {"shape": shape, "groups": groups, "fit": fitted}


def score(image, fitted, template=None):
    if image.shape != tuple(fitted["shape"]):
        raise ValueError("Image geometry differs from fit data")
    if template is not None and template.shape != image.shape:
        raise ValueError("Template shape differs from test image")
    field = image if template is None else image - template
    result = np.zeros((image.shape[0] - 2, image.shape[1] - 2), dtype=np.float32)
    for (ys, xs), (rows, means, scales) in zip(tiles(image.shape, fitted["groups"]), fitted["fit"]):
        target = result[ys, xs]
        for row, mean, scale in zip(rows, means, scales):
            residual = np.full_like(target, -mean if template is None else 0)
            for index in np.flatnonzero(row):
                dy, dx = divmod(index, PATCH)
                residual += row[index] * field[ys.start + dy:ys.stop + dy, xs.start + dx:xs.stop + dx]
            np.maximum(target, np.abs(residual) / scale, out=target)
    return result


def diagnostics(model):
    groups = []
    for rows, _, scales in model["fit"]:
        _, singular, right = np.linalg.svd(rows, full_matrices=True)
        tolerance = max(rows.shape) * np.finfo(float).eps * singular[0]
        rank = int(np.sum(singular > tolerance))
        operator = rows / scales[:, None]
        gain = np.max(np.abs(operator), axis=0)
        gain_pairs = [
            (i, j, float(np.max(np.abs(operator[:, i] + operator[:, j]))),
             float(np.max(np.abs(operator[:, i] - operator[:, j]))))
            for i, j in combinations(range(DIM), 2)
        ]
        groups.append({
            "rank": rank, "rank_tolerance": tolerance, "null_basis": right[rank:].T.tolist(),
            "rows": rows.tolist(), "single_pixel_gain": gain.tolist(),
            "double_pixel_gain_i_j_same_opposite": gain_pairs,
            "covered_offsets": np.flatnonzero(np.any(rows != 0, axis=0)).tolist(),
        })
    return groups
