from itertools import combinations

import numpy as np


def view_classes(labels):
    # The first entry is a placeholder in all_label_with_name.json.
    classes = set(labels[1:])
    if any(not isinstance(x, int) or not 0 <= x < 1600 for x in classes):
        raise ValueError('Object class outside the 1600-class vocabulary')
    return classes


def object_counting(obj_lists):
    counts = np.zeros((1600, 1600), dtype=np.int64)
    for labels in obj_lists:
        for x, y in combinations(view_classes(labels), 2):
            counts[x, y] += 1
            counts[y, x] += 1
    return counts
