import json


def load_candidates(path, scans):
    """Use exactly the candidate graph consumed by the trajectory dataset."""
    with open(path) as source:
        graph = json.load(source)
    result = {scan: {} for scan in scans}
    for key, neighbors in graph.items():
        scan, vp = key.rsplit('_', 1)
        if scan in result:
            result[scan][vp] = list(neighbors)
    for scan, nodes in result.items():
        if not nodes:
            raise ValueError(f'Missing candidate graph for training scan {scan}')
    return result
