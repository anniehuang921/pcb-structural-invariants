"""Exact integer and finite-field checks. Only NumPy required."""
from collections import Counter, defaultdict
import numpy as np

Q = 257


def checks(patches, layout="both", finite=True):
    patches = np.asarray(patches, dtype=np.int32)
    rows = patches.sum(axis=-1, dtype=np.int32)
    if layout == "rows":
        values = rows
    else:
        other = rows if layout == "repeat" else patches.sum(axis=-2, dtype=np.int32)
        values = np.concatenate((rows, other), axis=-1)
    return values % Q if finite else values


def key(vector):
    return np.asarray(vector, dtype="<i2").tobytes()


def patterns(w, amps, pairs=False):
    yield (), 0
    for p in range(w*w):
        supports = [(p,)]
        if pairs and p%w+1 < w:
            supports.append((p,p+1))
        if pairs and p//w+1 < w:
            supports.append((p,p+w))
        for support in supports:
            for a in amps:
                yield support, a


def signature(w, support, a, layout, finite):
    row = np.zeros(w, dtype=int)
    col = row.copy()
    for p in support:
        i,j = divmod(p,w)
        row[i] += a
        col[j] += a
    v = row if layout == "rows" else np.r_[row, row if layout=="repeat" else col]
    return v%Q if finite else v


def tolerance(states, limit=16):
    counts = Counter(map(key,states))
    zero = key(np.zeros(states.shape[1]))
    ranked = sorted(counts, key=lambda k:(-counts[k],k))
    return [np.frombuffer(k,"<i2").astype(np.int32) for k in [zero]+[k for k in ranked if k!=zero][:limit-1]]


def make_index(w, layout, finite, bank, amps, pairs):
    entries = defaultdict(list)
    for support,a in patterns(w,amps,pairs):
        v=signature(w,support,a,layout,finite)
        for t in bank:
            s=v+t
            entries[key(s%Q if finite else s)].append((support,a))
    return entries


def feasible(items, base):
    return {(s,a) for s,a in items if all(0 <= int(base[p])+a <= 255 for p in s)}
