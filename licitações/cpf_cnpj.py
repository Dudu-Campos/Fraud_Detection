import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import matplotlib.patches as patches
import networkx as nx
import plotly.graph_objs as go


empresas = pl.read_csv("/srv12t/educampos/Fraud_Detection/data_process/unique_participants.csv",schema_overrides={"Código Participante":pl.String})
socios = pl.read_csv("/srv12t/educampos/Fraud_Detection/data_process/socios.csv",schema_overrides={"cnpj":pl.String})
print(empresas.shape)
print(socios.shape)
    
empresas_com_socios = empresas.join(socios,left_on="Código Participante",right_on="cnpj")



Graph = nx.from_pandas_edgelist(df=empresas_com_socios.head(10000),
                                       source="Código Participante",
                                       target="cpf_cnpj_socio",
                                       create_using=nx.DiGraph())



def plot_interactive_egonet(G, suspicious_nodes=[]):
    """
    # TODO
    """
    
    edge_x = []
    edge_y = []
    pos = nx.layout.spring_layout(G)
    
    
    for edge in G.edges():
        x0, y0 = pos.get(edge[0])
        x1, y1 = pos.get(edge[1])
        edge_x.append(x0)
        edge_x.append(x1)
        edge_x.append(None)
        edge_y.append(y0)
        edge_y.append(y1)
        edge_y.append(None)

    edge_trace = go.Scatter(x=edge_x, y=edge_y,
        line=dict(width=0.5, color='#888'), hoverinfo='none', mode='lines')

    node_x = []
    node_y = []
    for node in G.nodes():
        x, y = pos.get(node)
        node_x.append(x)
        node_y.append(y)

    node_trace = go.Scatter(x=node_x, y=node_y,
        mode='markers', hoverinfo='text',
        marker=dict(showscale=True, colorscale='YlGnBu', reversescale=True, color=[], size=15,
                    colorbar=dict(
                        thickness=15,
                        title='Node Connections',
                        xanchor='left',
                        titleside='right'
                    ),
            line_width=2))

    node_adjacencies = []
    node_text = []

    for node, adjacencies in enumerate(G.adjacency()):
        node_adjacencies.append(len(adjacencies[1])) # number of adjacencies to use as color
        node_text.append('Node ID: ' + str(list(G.nodes())[node]) + ', #connections: ' + str(len(adjacencies[1])))
    
    for s in suspicious_nodes:
        node_adjacencies[s] = 'red'

    node_trace.marker.color = node_adjacencies
    node_trace.text = node_text

    fig_plotly_graph_spring_layout = go.Figure(data=[edge_trace, node_trace],
                    layout=go.Layout(
                        #title='Deep dive on suspicious nodes',
                        titlefont_size=16, showlegend=False, hovermode='closest',
                        margin=dict(b=20,l=5,r=5,t=40),
                        annotations=[ dict(
                            showarrow=True,
                            xref="paper",
                            yref="paper",
                            x=0.005, y=-0.002 ) ],
                    # width=1200,
                    height=600,
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                   )
    fig_plotly_graph_spring_layout.show()


from collections import Counter

import logging
import random
import sys
from collections import namedtuple
from math import inf

import numpy as np
import scipy.io
import scipy.sparse


EPSILON = 1e-05


logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class CostTracker:
    """
    Convenience cost tracking
    """

    def __init__(self):
        self._cost_history = [(0, 0), (0, 0)]

    def track(self, cost):
        """
        Add an observation to the history
        :param cost: tuple of total and block costs
        """
        self._cost_history.append(cost)

    @property
    def current_cost_str(self):
        """
        Construct a human-readable string
        """
        current_cost = self._cost_history[-1]
        previous_cost = self._cost_history[-2]
        return "Global: {} ({}) Block-encoding: {} ({})".format(
            current_cost[0],
            current_cost[0] - previous_cost[0],
            current_cost[1],
            current_cost[1] - previous_cost[1]
        )

    @property
    def matlab_style_cost(self):
        """
        cost 8233 (C2: 8205)
        """
        return "cost {:.0f} (C2: {:.0f})".format(*self._cost_history[-1])

    @property
    def current_block_cost(self):
        """
        Get the current block encoding cost
        """
        return self._cost_history[-1][1]

    @property
    def current_total_cost(self):
        """
        Get the current total cost
        """
        return self._cost_history[-1][0]

    def global_improved(self):
        """
        Evaluate whether the global cost went down
        """
        return self._cost_history[-1][0] < self._cost_history[-2][0]

    def block_improved(self):
        """
        Evaluate whether the block cost went down
        """
        return self._cost_history[-1][1] < self._cost_history[-2][1]

def plot_cross_associations(sparse_matrix, markersize=2):
    """
    Find cross associations in the given adjacency matrix

    Parameters
    ----------
    sparse_matrix: matrix
        adjacency matrix to find cross associations
    markersize: int
        size of the marker to show the correspondences in the plot
    """

    # Run algorithm to find cross associations
    matrix = Matrix(sparse_matrix)
    cluster_search = ClusterSearch(matrix)
    cluster_search.run()
    col_counter = Counter(cluster_search._matrix.col_clusters)
    row_counter = Counter(cluster_search._matrix.row_clusters)
    height, width = np.shape(cluster_search._matrix.matrix)

    # Plot results
    fig_cross_associations = plt.figure()
    ax1 = fig_cross_associations.add_subplot(111)
    ax1.set_xlim(right=width)
    ax1.set_ylim(top=height)
    ax1.set_ylabel('source')
    ax1.set_xlabel('destination')
    col_offset = 0
    for col, col_len in col_counter.most_common():
        row_offset = 0
        for row, row_len in row_counter.most_common():

            ax1.add_patch(
                patches.Rectangle(
                    (col_offset * 1.0, row_offset * 1.0),
                    (col_offset + col_len) * 1.0,
                    (row_offset + row_len) * 1.0,
                    facecolor=None,
                    color=None,
                    edgecolor="#0000FF",
                    linewidth=0.5,
                    fill=False
                )
            )
            row_offset += row_counter[row]
        col_offset += col_counter[col]

    ax1.spy(cluster_search._matrix.transformed_matrix, markersize=markersize, color='black')
    ax1.set_aspect('equal', adjustable='box')

    return fig_cross_associations


import random

class ClusterSearch:
    """
    Search for a good clustering: add a new cluster, reshape old clusters
    """

    def __init__(self, matrix_object, random_seed=42):
        self._matrix = matrix_object
        self._num_row_clusters = 1
        self._num_col_clusters = 1
        self._random_seed = random_seed
        self._tracker = CostTracker()
        np.random.seed(self._random_seed)
        random.seed(self._random_seed)
        self.best_cost = inf
        self.best_so_far = None

    def track(self):
        """
        Add a tracking observation to the history
        """
        self._tracker.track(self._matrix.cost)

    def get_cost_string(self, style="col"):
        if style == 'col':
            fstring = '## (k={:d}) l={:d} Current {}'
        elif style == 'row':
            fstring = '## k={:d} (l={:d}) Current {}'
        elif style == 'final':
            fstring = '## k={:d} l={:d} Final {}'
        return fstring.format(
            self._matrix.num_row_clusters,
            self._matrix.num_col_clusters,
            self._tracker.matlab_style_cost
        )

    def update_best(self):
        if self._tracker.current_total_cost < self.best_cost:
            self.best_cost = self._tracker.current_total_cost
            self.best_so_far = (
                self._matrix.row_clusters[:],
                self._matrix.col_clusters[:])

    def run(self):
        """
        Run the clustering algorithm
        """
        _axis = namedtuple("Axis", ("add_cluster", "reshape", "style"))
        col_axis = _axis(self.add_col_cluster, self.reshape_col, "col")
        row_axis = _axis(self.add_row_cluster, self.reshape_row, "row")
        self.track()
        logger.debug("## Starting {}".format(self._tracker.matlab_style_cost))
        while True:
            for axis in (col_axis, row_axis):
                axis.add_cluster()
                axis.reshape()
                self._matrix.defrag_clusters()
                self.track()
                logger.debug(self.get_cost_string(style=axis.style))
                self.update_best()
            if self._tracker.current_block_cost == 0:
                break
            if not self._tracker.global_improved():
                break
        (self._matrix._row_clusters,
         self._matrix._col_clusters) = self.best_so_far
        self._matrix.defrag_clusters()
        self.track()
        logger.debug(self.get_cost_string(style="final"))
        # plot_shaded(self._matrix)
        # plot_spy(self._matrix)

    def _reshape(self, orientation="row"):
        """
        Given a clustering, see if it can be improved.
        """
        if orientation == "row":
            cluster_labels = self._matrix.row_clusters
            update_function = self._matrix.update_row_cluster
        elif orientation == "col":
            cluster_labels = self._matrix.col_clusters
            update_function = self._matrix.update_col_cluster
        cluster_ids = np.unique(cluster_labels)

        while True:
            start_cost = self._matrix.cost[1]
            for idx, _ in enumerate(cluster_labels):
                best_alternative = -1
                current_cost = float('inf')
                for alternative in cluster_ids:
                    update_function(idx, alternative)
                    new_cost = self._matrix.cost[1]
                    if new_cost < current_cost:
                        current_cost = new_cost
                        best_alternative = alternative
                update_function(idx, best_alternative)

            # in practice, reshape won't ever increase start cost
            if self._matrix.cost[1] >= start_cost:
                break

            logger.debug("Intermediate cost {:.0f} (C2: {:.0f})".format(
                *self._matrix.cost))

    def reshape_col(self):
        """
        reshape the column clusters
        """
        self._reshape(orientation="col")

    def reshape_row(self):
        """
        reshape the row clusters
        """
        self._reshape(orientation="row")

    def add_col_cluster(self):
        """
        Add a new column cluster
        """
        self._add_cluster(orientation="col")

    def add_row_cluster(self):
        """
        Add a new row cluster
        """
        self._add_cluster(orientation="row")

    def _add_cluster(self, orientation="row"):
        """
        Add a new row or column cluster
        """
        # do this while Dnz and Nxy will agree
        cluster_index, cluster_entropy = self._matrix.max_entropy_cluster(
            orientation=orientation)

        if orientation == "col":
            self._matrix.hstack_dnz()
            cluster_labels = self._matrix.col_clusters
            update_function = self._matrix.update_col_cluster
        elif orientation == "row":
            self._matrix.vstack_dnz()
            cluster_labels = self._matrix.row_clusters
            update_function = self._matrix.update_row_cluster

        new_cluster_index = max(cluster_labels) + 1
        for idx in self._matrix.cluster_members(
                cluster_index, orientation=orientation):
            original = cluster_labels[idx]
            update_function(idx, new_cluster_index)
            new_entropy = self._matrix.entropy_of_cluster(
                cluster_index, orientation=orientation)
            if new_entropy <= cluster_entropy - EPSILON:
                cluster_entropy = new_entropy
            else:
                update_function(idx, original)


from collections import Counter, defaultdict

import numpy as np
from numpy import ceil, exp, isfinite, log2

class Matrix:
    """ spare matrix and all the parameters """

    def __init__(self, matrix_object):
        # the _matrix object is assumed to be a csc matrix
        self._matrix = matrix_object
        num_rows, num_cols = self._matrix.shape
        self._row_clusters = [0] * num_rows
        self._col_clusters = [0] * num_cols
        self._D_non_zero = None
        self._cached_max_row_cluster = max(self._row_clusters)
        self._cached_max_col_cluster = max(self._col_clusters)
        self._dok_copy = matrix_object.asformat("dok")
        self._csr_copy = matrix_object.asformat("csr")

    @staticmethod
    def _cluster_sizes(ary, max_idx):
        c = Counter(ary)
        zeros = [0] * (max_idx + 1)
        for cidx in c:
            zeros[cidx] += c[cidx]
        return zeros

    @property
    def matrix(self):
        """
        Return the sparse matrix object
        """
        return self._matrix

    @property
    def col_clusters(self):
        """
        Return array of column cluster assignments
        """
        return self._col_clusters

    @property
    def row_clusters(self):
        """
        Return array of row cluster assignments
        """
        return self._row_clusters

    @staticmethod
    def _resequence(cluster_labels):
        """
        Yield a squashed version of the cluster indexes.
        :param cluster_labels: the cluster index values
        """
        mp = {b: a for a, b in enumerate(sorted(np.unique(cluster_labels)))}
        for elem in cluster_labels:
            yield mp[elem]

    def defrag_clusters(self):
        """
        Remove empty clusters
        """
        self._row_clusters = [_ for _ in self._resequence(self._row_clusters)]
        self._col_clusters = [_ for _ in self._resequence(self._col_clusters)]
        self._D_non_zero = None
        self._cached_max_col_cluster = max(self._col_clusters)
        self._cached_max_row_cluster = max(self._row_clusters)

    @property
    def row_cluster_sizes(self):
        """
        Return array of row cluster sizes, including empty clusters
        """
        return self._cluster_sizes(self._row_clusters,
                                   self._cached_max_row_cluster)

    @property
    def col_cluster_sizes(self):
        """
        Return array of col cluster sizes, including empty clusters
        """
        return self._cluster_sizes(self._col_clusters,
                                   self._cached_max_col_cluster)

    @property
    def num_row_clusters(self):
        """
        Return the number of row clusters
        """
        return len(self.row_cluster_sizes)

    @property
    def num_col_clusters(self):
        """
        Return the number of column clusters
        """
        return len(self.col_cluster_sizes)

    @property
    def D_non_zero(self):
        """
        Return the non-zero counts of the cross associations.

        This is a heavy computation, so we cache and update as much as
        possible
        """
        if self._D_non_zero is None:
            self._D_non_zero = np.zeros(
                (self.num_row_clusters, self.num_col_clusters))
            for i in range(self.num_row_clusters):
                rX = np.ravel(np.nonzero(np.array(self._row_clusters) == i))
                for j in range(self.num_col_clusters):
                    cX = np.ravel(np.nonzero(np.array(self._col_clusters) == j))
                    self._D_non_zero[i, j] = np.sum(self._dok_copy[rX, :][:, cX])       
        return self._D_non_zero

    @property
    def co_cluster_sizes(self):
        """
        Return the co-cluster sizes (Nxy)
        """
        return np.outer(
            self.row_cluster_sizes,
            self.col_cluster_sizes
        )

    def _entropy_terms(self):
        Dnz = self.D_non_zero
        Nxy = self.co_cluster_sizes
        if Dnz.shape != Nxy.shape:
            self._D_non_zero = None
            Dnz = self.D_non_zero
        Dz = Nxy - Dnz

        assert np.all(Dnz >= 0)
        assert np.all(Dz >= 0)

        Pz = Dz / Nxy
        Pz[~isfinite(Pz)] = 0
        Pnz = Dnz / Nxy
        Pnz[~isfinite(Pnz)] = 0
        entropy_terms = np.multiply(Dz, entropy_bits(Pz)) + \
            np.multiply(Dnz, entropy_bits(Pnz))
        return entropy_terms

    @property
    def cost(self):
        """
        returns:(total encoding cost, per-block 0/1s only)
        """
        # col and row
        cost = logstar(self.num_col_clusters) + \
            logstar(self.num_row_clusters)
        # cluster sizes
        cost += self._cluster_size_cost
        cost += int_bits(self.co_cluster_sizes + 1).sum()
        entropy_terms = self._entropy_terms()
        # block cost
        per_block_cost = ceil(entropy_terms.sum())
        cost += per_block_cost
        return cost, per_block_cost

    @property
    def _cluster_size_cost(self):
        """
        Compute the cost of the cluster sizes
        """
        return _rc_cluster_cost(self.row_cluster_sizes) + \
            _rc_cluster_cost(self.col_cluster_sizes)

    def _cluster_entropies(self, orientation="row"):
        """
        Compute the row or column block entropies
        :param orientation: row or col
        """
        entropy_terms = self._entropy_terms()
        if orientation == 'col':
            return np.sum(entropy_terms, axis=0) / self.col_cluster_sizes
        elif orientation == 'row':
            return np.sum(entropy_terms, axis=1) / self.row_cluster_sizes

    def max_entropy_cluster(self, orientation="row"):
        """
        Return the value and index of the worst cluster for the given
        orientation

        :param orientation: row or column
        """
        entropies = self._cluster_entropies(orientation=orientation)
        idx = np.argmax(entropies)
        val = entropies[idx]
        return idx, val

    def entropy_of_cluster(self, index, orientation="row"):
        """
        :param index: index of the cluster to check
        :param orientation: row or col
        """
        return self._cluster_entropies(orientation=orientation)[index]

    def cluster_members(self, index, orientation="row"):
        """
        return the index values that belong to the cluster

        :param index: the index value
        :param orientation: row or column
        """
        if orientation == 'row':
            Q = self._row_clusters
        elif orientation == 'col':
            Q = self._col_clusters
        return [_ for _, i in enumerate(Q) if i == index]

    def _get_row(self, index):
        row_values = self._csr_copy[index]
        # if this is scipy, not numpy, get the proper values
        try:
            row_values = row_values.toarray()[0]
        except AttributeError:
            pass
        return row_values

    def _get_col(self, index):
        col_values = self._matrix[:, index]
        # if this is scipy, not numpy, get the proper values
        try:
            col_values = col_values.toarray()
        except AttributeError:
            pass
        return col_values

    def hstack_dnz(self):
        """
        Add a column for new counts
        """
        extra_cluster = [[0.] for _ in range(self._D_non_zero.shape[0])]
        self._D_non_zero = np.hstack((self.D_non_zero, extra_cluster))
        self._cached_max_col_cluster += 1

    def vstack_dnz(self):
        """
        Add a row for new counts
        """
        extra_cluster = [0. for _ in range(self._D_non_zero.shape[1])]
        self._D_non_zero = np.vstack((self.D_non_zero, extra_cluster))
        self._cached_max_row_cluster += 1

    @property
    def transformed_matrix(self):
        """
        return seriated matrix
        """
        cx = Counter(self.col_clusters)
        idx_x = []
        for cluster_id, _ in cx.most_common():
            idx_x += self.cluster_members(cluster_id, orientation="col")
        cy = Counter(self.row_clusters)
        idx_y = []
        for cluster_id, _ in cy.most_common():
            idx_y += self.cluster_members(cluster_id, orientation="row")
        # this index trick may depend on the type
        return self._matrix[:, idx_x][idx_y]

    def update_col_cluster(self, index, new_col_cluster):
        """
        Update a cluster index
        :param index: the index to update
        :param new_col_cluster: the new col cluster
        """
        old_col_cluster = self._col_clusters[index]
        if old_col_cluster == new_col_cluster:
            return
        col_values = self._get_col(index)
        dnz_deltas = defaultdict(int)
        for i, v in enumerate(col_values):
            dnz_deltas[self._row_clusters[i]] += v
        for k in dnz_deltas:
            self._D_non_zero[k, old_col_cluster] -= dnz_deltas[k]
            self._D_non_zero[k, new_col_cluster] += dnz_deltas[k]

        self._col_clusters[index] = new_col_cluster

    def update_row_cluster(self, index, new_row_cluster):
        """
        Update a cluster index
        :param index: the index to update
        :param new_row_cluster: the new row cluster
        """
        old_row_cluster = self._row_clusters[index]
        if old_row_cluster == new_row_cluster:
            return
        row_values = self._get_row(index)
        dnz_deltas = defaultdict(int)
        for i, v in enumerate(row_values):
            dnz_deltas[self._col_clusters[i]] += v
        for k in dnz_deltas:
            self._D_non_zero[old_row_cluster, k] -= dnz_deltas[k]
            self._D_non_zero[new_row_cluster, k] += dnz_deltas[k]
        self._row_clusters[index] = new_row_cluster


def entropy_bits(ary):
    """ -log2 of ary, defining -log2(0) ~approx Inf """
    ary += exp(-700)
    return -log2(ary)


def logstar(num):
    """ log-star (universal integer code length) of num """
    ell = 0
    while num > 1:
        ell += 1
        num = log2(num)
    return ell


def int_bits(ary):
    """ log2 of A, defining log2(0) = 0 and rounding up """
    ary[ary == 0] = 1
    return ceil(log2(ary))


def _rc_cluster_cost(ary):
    """ cluster cost for row and column groupings helper """
    dim = len(ary)
    cst = np.cumsum(ary)
    cst = cst[::-1] - dim + range(1, dim + 1)
    return sum(int_bits(cst))

image = plot_cross_associations(nx.adjacency_matrix(Graph))
image.savefig(""" Cross_ass """)