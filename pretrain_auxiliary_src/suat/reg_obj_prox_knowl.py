from collections import Counter, defaultdict

from .obj_pro_knowl import view_classes


def top_objects(views, rooms, k=5):
    """A class contributes at most once per panoramic viewpoint to room counts."""
    by_viewpoint = defaultdict(set)
    for (scan, vp, _), labels in views.items():
        by_viewpoint[scan, vp].update(view_classes(labels))
    counts = [Counter() for _ in range(31)]
    for (scan, vp), classes in by_viewpoint.items():
        counts[rooms[scan][vp]].update(classes)
    return {i: sorted(row, key=lambda x: (-row[x], x))[:k] for i, row in enumerate(counts)}
