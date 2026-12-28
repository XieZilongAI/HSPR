import numpy as np

from .reg_sub_area import room_subarea
from .calcu_prox import calculated_reg_proximity


def construct_reg_prox(graphs, rooms):
    counts = np.zeros((31, 31), dtype=np.int64)
    for scan, graph in graphs.items():
        for (_, a), (_, b) in room_subarea(graph, rooms[scan]):
            counts[a, b] += 1
            counts[b, a] += 1
    return calculated_reg_proximity(counts)
