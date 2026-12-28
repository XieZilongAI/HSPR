import networkx as nx


def room_subarea(candidates, labels):
    """Contract each connected component of a single type into one region."""
    graph = nx.Graph(candidates)
    regions = {}
    for node in graph:
        if node not in labels or not 0 <= labels[node] < 31:
            raise ValueError(f'Missing or invalid room label for viewpoint {node}')
    same = nx.Graph()
    same.add_nodes_from(graph)
    same.add_edges_from((a, b) for a, b in graph.edges if labels[a] == labels[b])
    for index, component in enumerate(nx.connected_components(same)):
        for vp in component:
            regions[vp] = (index, labels[vp])
    # Each boundary counts once even if several viewpoint edges cross it.
    return {tuple(sorted((regions[a], regions[b]))) for a, b in graph.edges
            if regions[a] != regions[b]}
