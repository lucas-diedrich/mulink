"""Query an adjacency matrix"""

from collections.abc import Callable, Iterable, Mapping

import mudata as md
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order


def get_descendants(vertices: int | Iterable[int], adjacency_matrix: csr_matrix) -> np.ndarray:
    """Get all descendants for a linked element or a list of linked elements

    Descendants represent vertices that can be reached from a node along the
    edge directionality.

    Parameters
    ----------
    vertices
        List of vertices for which the descendants should be queried.
    adjacency_matrix
        Adjacency matrix which indicates that u -> v (u maps to v)
        if (u, v) is nonzero.

    Returns
    -------
    List of successors of the provided vertices
    """
    vertices = [vertices] if isinstance(vertices, int) else vertices

    # Exclude self (first node in results as results represent a tree)
    # This is necessary to allow for the option to exclude self from queries
    descendants = np.concatenate(
        [
            breadth_first_order(adjacency_matrix, i_start=vertix, directed=True, return_predecessors=False)[1:]
            for vertix in vertices
        ]
    )

    # N:M mapping might yield redundant features - only return unique features
    return np.unique(descendants)


def get_ancestors(vertices: int | Iterable[int], adjacency_matrix: csr_matrix) -> np.ndarray:
    """Get all ancestors for a linked element or a list of linked elements

    A direct ancestors represents a vertix that can be reached from a node against the
    edge directionality.

    Returns
    -------
    List of ancestors of the provided vertices
    """
    vertices = [vertices] if isinstance(vertices, int) else vertices

    # Transpose adjacency matrix so that edge directions become inverted.
    # scipy converts to CSR in `breadth_first_order`, so this prevents repetitive conversions
    # Exclude self (first node in results as results represent a tree)
    # This is necessary to allow for the option to exclude self from queries
    inverted_adjacency_matrix = csr_matrix(adjacency_matrix.T)
    ancestors = np.concatenate(
        [
            breadth_first_order(inverted_adjacency_matrix, i_start=vertix, directed=True, return_predecessors=False)[1:]
            for vertix in vertices
        ]
    )

    # N:M mapping might yield redundant features - only return unique features
    return np.unique(ancestors)


def filter_modality_members(vertices: Iterable[int], varmap: Mapping, mods: Iterable[str]) -> np.ndarray:
    """Filter for all vertices that are member in a modality

    Parameters
    ----------
    vertices
        Global integer position of vertix in mdata object
    varmap
        Modality map of the linked axis, i.e. `mdata.varmap` (`mdata.axis == 0`) or `mdata.obsmap` (`mdata.axis == 1`)
    modalities
        Modalities to consider

    Returns
    -------
    Vertices that are members of the provided modalities
    """
    # Flatten as varmap is a 1d array
    allowed_indices = np.concatenate([np.flatnonzero(varmap[mod]) for mod in mods])

    return vertices[np.isin(vertices, allowed_indices)]


def _raise_on_missing(indexer: np.ndarray, labels: list[str]) -> None:
    """Raise informative error if a linked element is missing

    Parameters
    ----------
    indexer
        Numpy array representing the position of labels in a :class:`pandas.Index`
    labels
        List of labels

    Raises
    ------
    KeyError
        If a label is missing
    """
    missing_indices = indexer == -1

    if np.any(missing_indices):
        missing_labels = [
            feature for feature, missing_index in zip(labels, missing_indices, strict=True) if missing_index
        ]
        raise KeyError(f"The index is missing the following labels: `{missing_labels}`")


class QueryAccessor:
    """Query functionality for mulink"""

    def __init__(self, link) -> None:
        self._link = link
        self._mdata = self._link._obj

    def _query(
        self,
        query_func: Callable[[np.ndarray, csr_matrix], np.ndarray],
        features: str | list[str],
        *,
        key: str = "link",
        include_self: bool = True,
        mods: str | list[str] | None = None,
    ) -> md.MuData:
        axis = self._link._axis
        adjacency_matrix = self._link._get_link(key)
        names = axis.get_names(self._mdata)

        features = [features] if isinstance(features, str) else features
        query_indices = names.get_indexer(features)

        _raise_on_missing(indexer=query_indices, labels=features)

        result_indices = query_func(vertices=query_indices, adjacency_matrix=adjacency_matrix)

        if include_self:
            result_indices = np.union1d(result_indices, query_indices)

        if mods is not None:
            mods = [mods] if isinstance(mods, str) else mods
            result_indices = filter_modality_members(
                vertices=result_indices, varmap=axis.get_modality_map(self._mdata), mods=mods
            )

        return self._mdata[axis.slicer(names[result_indices])]

    def descendants(
        self,
        features: str | list[str],
        *,
        key: str = "link",
        include_self: bool = True,
        include_mods: str | list[str] | None = None,
    ) -> md.MuData:
        """Get descendants of linked elements

        Parameters
        ----------
        features
            Linked elements to query for, i.e. variables (`mdata.axis == 0`) or observations (`mdata.axis == 1`)
        key
            Name of the link in `mdata.varp`/`mdata.obsp` that represents the mulink graph
        include_self
            Whether to include the queried linked elements in the results.
        include_mods
            Only include linked elements from the provided `mdata.mods` in the results.
            If `None`, includes members of all modalities.


        Examples
        --------

        .. code-block:: python

            mdata = mulink.simulate.hierarchical_mudata(n_mod=3)

            mdata.link.query.descendants(features="mod0-0")
            mdata.link.query.descendants(features=["mod0-0", "mod0-1"])

        """
        return self._query(
            query_func=get_descendants, features=features, key=key, include_self=include_self, mods=include_mods
        )

    def ancestors(
        self,
        features: str | list[str],
        *,
        key: str = "link",
        include_self: bool = True,
        include_mods: str | list[str] | None = None,
    ) -> md.MuData:
        """Get ancestors of linked elements

        Parameters
        ----------
        features
            Linked elements to query for, i.e. variables (`mdata.axis == 0`) or observations (`mdata.axis == 1`)
        key
            Name of the link in `mdata.varp`/`mdata.obsp` that represents the mulink graph
        include_self
            Whether to include the queried linked elements in the results.
        include_mods
            Only include linked elements from the provided `mdata.mods` in the results.
            If `None`, includes members of all modalities.

        Examples
        --------

        .. code-block:: python

            mdata = mulink.simulate.hierarchical_mudata(n_mod=3)

            mdata.link.query.ancestors(features="mod2-0")
            mdata.link.query.ancestors(features=["mod2-0", "mod2-1"])

        """
        return self._query(
            query_func=get_ancestors, features=features, key=key, include_self=include_self, mods=include_mods
        )
