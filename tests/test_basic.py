import anndata as ad
import mudata as md
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal
from scipy.sparse import csr_array

import mulink


class TestAddLink:
    def test_add_link__stores_key(self) -> None:
        rna = ad.AnnData(np.array([[1, 2]]))
        rna.var_names = ["a", "b"]
        mdata = md.MuData({"rna": rna})

        adj = csr_array(np.array([[0, 1], [0, 0]]))
        mdata.link.add_link(adj)  # type: ignore

        # varp
        assert "link" in mdata.varp
        assert isinstance(mdata.varp["link"], csr_array)
        # uns
        assert "mulink" in mdata.uns
        assert "link" in mdata.uns["mulink"]["links"]

    def test_add_link__custom_key(self) -> None:
        rna = ad.AnnData(np.array([[1, 2]]))
        rna.var_names = ["a", "b"]
        mdata = md.MuData({"rna": rna})

        adj = csr_array(np.array([[0, 1], [0, 0]]))
        mdata.link.add_link(adj, key="custom")  # type: ignore

        assert "custom" in mdata.varp
        assert "custom" in mdata.uns["mulink"]["links"]

    def test__add_link__multiple_keys(self, simple_mudata) -> None:
        mdata = simple_mudata.copy()
        assert "link" in mdata.varp
        assert "link" in mdata.uns["mulink"]["links"]

        adj = csr_array(np.zeros(shape=(mdata.n_var, mdata.n_var)))
        mdata.link.add_link(adj, key="custom")  # type: ignore

        # Old keys are retained
        assert "link" in mdata.varp
        assert "link" in mdata.uns["mulink"]["links"]
        # New keys added
        assert "custom" in mdata.varp
        assert "custom" in mdata.uns["mulink"]["links"]

    def test_add_link__wrong_axis_raises(self):
        mdata = md.MuData(axis=-1)  # shared observations and variables

        with pytest.raises(NotImplementedError, match="Shared axis"):
            mdata.link.add_link(link=csr_array([[]]))

    def test_add_link__obs_axis_stores_in_obsp(self) -> None:
        sc = ad.AnnData(np.array([[1]]), obs=pd.DataFrame(index=["a"]))
        spatial = ad.AnnData(np.array([[2]]), obs=pd.DataFrame(index=["b"]))
        mdata = md.MuData({"sc": sc, "spatial": spatial}, axis=1)

        adj = csr_array(np.array([[0, 1], [0, 0]]))
        mdata.link.add_link(adj)  # type: ignore

        assert "link" in mdata.obsp
        assert isinstance(mdata.obsp["link"], csr_array)
        assert "link" not in mdata.varp
        assert "link" in mdata.uns["mulink"]["links"]


class TestLink:
    def test_returns_dataframe(self, simple_mudata) -> None:
        result = simple_mudata.link.link()

        assert isinstance(result, pd.DataFrame)

    def test_index_and_columns_match_var_names(self, simple_mudata) -> None:
        result = simple_mudata.link.link()

        assert_array_equal(result.index, simple_mudata.var_names)
        assert_array_equal(result.columns, simple_mudata.var_names)

    def test_index_and_columns_match_obs_names(self, simple_obs_mudata) -> None:
        result = simple_obs_mudata.link.link()

        assert_array_equal(result.index, simple_obs_mudata.obs_names)
        assert_array_equal(result.columns, simple_obs_mudata.obs_names)
        np.testing.assert_array_equal(result.values, simple_obs_mudata.obsp["link"].toarray())

    @pytest.mark.parametrize("key", [None, "link"])
    def test_values_match_adjacency(self, simple_mudata, key: str | None) -> None:
        result = simple_mudata.link.link(key=key)
        expected = simple_mudata.varp["link"].toarray()

        np.testing.assert_array_equal(result.values, expected)

    def test_none_raises_for_multiple_keys(self, simple_mudata) -> None:
        """Test that in ambiguous key retrieval (order of keys is not guaranteed), link() raises"""
        mdata = simple_mudata.copy()
        mdata.link.add_link(csr_array(np.zeros(shape=(mdata.n_var, mdata.n_var))), key="custom")

        with pytest.raises(ValueError, match="must be given explicitly"):
            mdata.link.link()

    def test_no_mulink_key_raises(self):
        mdata = md.MuData()

        with pytest.raises(KeyError, match="Expected link metadata"):
            mdata.link.link()  # type: ignore


class TestMeta:
    @pytest.mark.parametrize("key", [None, "link"])
    def test_returns_linkschema(self, simple_mudata, key: str | None) -> None:
        result = simple_mudata.link.meta(key=key)

        assert isinstance(result, mulink.schema.LinkSchema)

    @pytest.mark.parametrize(("fixture", "axis"), [("simple_mudata", "var"), ("simple_obs_mudata", "obs")])
    def test_meta_schema_matches_expectations(self, request, fixture, axis) -> None:
        mdata = request.getfixturevalue(fixture)

        result = mdata.link.meta().model_dump(mode="json")
        expected = mulink.schema.LinkSchema(axis=axis, semantics=None).model_dump(mode="json")

        assert result == expected

    def test_none_raises_for_multiple_keys(self, simple_mudata) -> None:
        """Test that in ambiguous key retrieval (order of keys is not guaranteed), meta() raises"""
        mdata = simple_mudata.copy()
        mdata.link.add_link(
            csr_array(np.zeros(shape=(mdata.n_var, mdata.n_var))), key="custom", semantics="no_connections"
        )

        with pytest.raises(ValueError, match="must be given explicitly"):
            mdata.link.meta()

    def test_no_mulink_key_raises(self):
        mdata = md.MuData()

        with pytest.raises(KeyError, match="Expected link metadata"):
            mdata.link.meta()
