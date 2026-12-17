"""Canonical BFS on the periodic quotient multigraph."""
from collections import deque
from functools import cmp_to_key

import networkx as nx
import numpy as np
import sympy as sp


def sym_graph_embedding(graph):
    """Solve the reduced graph Laplacian over the rationals with vertex 0 fixed."""
    lap = nx.laplacian_matrix(graph).todense()
    rhs = np.zeros((len(graph), 3), dtype=np.int64)
    for _, _, edge in graph.edges(data=True):
        i, j = edge["direction"]
        rhs[i] += edge["vector"]
        rhs[j] -= edge["vector"]
    positions = sp.zeros(len(graph), 3)
    positions[1:, :] = sp.Matrix(lap[1:, 1:]).LUsolve(sp.Matrix(rhs[1:]))
    return positions


def barycenter_disp(atoms, graph):
    pos = atoms.get_scaled_positions()
    total = np.zeros_like(pos)
    degree = np.zeros(len(pos))
    for _, _, edge in graph.edges(data=True):
        i, j = edge["direction"]
        if i != j:
            total[i] += pos[j] + edge["vector"]
            total[j] += pos[i] - edge["vector"]
            degree[i] += 1
            degree[j] += 1
    return pos - total / degree[:, None]


def bfs_sorting(atoms, graph, source):
    bary = sym_graph_embedding(graph)
    disp = barycenter_disp(atoms, graph)
    queue = deque([source])
    order = [source]
    seen = {source}
    while queue:
        s = queue.popleft()
        # All parallel edge translations are integers and vanish modulo one.
        keys = {i: tuple(v % 1 for v in bary.row(i) - bary.row(s))
                for i in graph.neighbors(s) if i not in seen}

        def compare(i, j):
            if keys[i] != keys[j]:
                return -1 if keys[i] < keys[j] else 1
            different = ~np.isclose(disp[i], disp[j])
            if not different.any():
                return i - j
            return -1 if (disp[i] - disp[j])[different][0] < 0 else 1

        neighbors = sorted(keys, key=cmp_to_key(compare))
        seen.update(neighbors)
        queue.extend(neighbors)
        order.extend(neighbors)
    return order
