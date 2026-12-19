"""Shared catalog mapping for all observation conditions."""

import numpy as np


def unique_ids(raw, k=256):
    """Resolve a collision by changing the shortest available suffix in item order."""
    raw = np.asarray(raw, dtype=np.int64)
    if raw.ndim != 2 or not raw.shape[1] or k < 1 or (raw < 0).any() or (raw >= k).any():
        raise ValueError("Expected a matrix of valid code indices")
    result = raw.copy()
    seen = set()
    offsets = {}
    for i, row in enumerate(raw):
        key = tuple(map(int, row))
        if key in seen:
            for width in range(1, raw.shape[1] + 1):
                prefix = key[:-width]
                start = 0
                for digit in key[-width:]:
                    start = start * k + digit
                stop = min(k**width, len(raw) + 1)
                for offset in range(offsets.get((key, width), 1), stop):
                    value = (start + offset) % (k**width)
                    suffix = []
                    for _ in range(width):
                        value, digit = divmod(value, k)
                        suffix.append(digit)
                    candidate = prefix + tuple(reversed(suffix))
                    if candidate not in seen:
                        offsets[key, width] = offset + 1
                        result[i] = candidate
                        key = candidate
                        break
                else:
                    offsets[key, width] = stop
                    continue
                break
            else:
                raise ValueError("Catalog exceeds the semantic ID capacity")
        seen.add(key)
    return result
