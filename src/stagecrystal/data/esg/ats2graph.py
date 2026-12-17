"""Element, symmetry and graph (ESG) ordering with a single origin."""
import networkx as nx
import numpy as np
from pymatgen.analysis.local_env import VoronoiNN
from pymatgen.io.ase import AseAtomsAdaptor
from spglib import get_symmetry_dataset

from .crystalgraph import bfs_sorting


def quot_gen(atoms, tol):
    structure = AseAtomsAdaptor.get_structure(atoms)
    graph = nx.MultiGraph()
    graph.add_nodes_from(range(len(atoms)))
    for i in graph.nodes:
        finder = VoronoiNN(tol=tol, cutoff=atoms.cell.cellpar()[:3].mean())
        for neighbor in finder.get_nn_info(structure, i):
            j = int(neighbor["site_index"])
            if i <= j:
                graph.add_edge(i, j, vector=np.asarray(neighbor["image"], dtype=np.int64),
                               direction=(i, j))
    return graph


def build_permutations(atoms, voronoi_tols, symprec):
    if len(atoms) == 1:
        return [[0]], None
    for tol in voronoi_tols:
        graph = quot_gen(atoms, tol)
        if nx.is_connected(graph):
            break
    else:
        raise ValueError("Disconnected Voronoi graph")
    cell = (np.asarray(atoms.cell), atoms.get_scaled_positions(), atoms.numbers)
    symmetry = get_symmetry_dataset(cell, symprec=symprec)
    if symmetry is None:
        raise ValueError("Cannot assign Wyckoff positions")
    groups = list(zip(atoms.numbers, symmetry.wyckoffs))
    source = min(range(len(atoms)), key=groups.__getitem__)
    order = bfs_sorting(atoms, graph, source)
    return [sorted(order, key=groups.__getitem__)], symmetry.number
