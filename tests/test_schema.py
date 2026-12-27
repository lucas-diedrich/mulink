"""Test mulink schema definition"""

import anndata as ad
import mudata as md
import numpy as np
import pytest
from pydantic import ValidationError
from scipy.sparse import csr_array

from mulink.schema import MULINK_SCHEMA_VERSION, LinkSchema, MuLinkSchema


@pytest.fixture
def mdata_var() -> md.MuData:
    """Minimal mudata object"""

    modalities = [
        {"name": "mod1", "shape": (3, 2)},
        {"name": "mod1", "shape": (3, 4)},
        {"name": "mod3", "shape": (3, 6)},
    ]
    mdata = md.MuData({mod["name"]: ad.AnnData(X=np.zeros(shape=mod["shape"])) for mod in modalities}, axis=0)
    mdata.var_names_make_unique()
    return mdata


@pytest.fixture
def mdata_obs() -> md.MuData:
    """Minimal mudata object"""

    modalities = [
        {"name": "mod1", "shape": (5, 6)},
        {"name": "mod1", "shape": (10, 6)},
        {"name": "mod3", "shape": (15, 6)},
    ]
    mdata = md.MuData({mod["name"]: ad.AnnData(X=np.zeros(shape=mod["shape"])) for mod in modalities}, axis=1)
    mdata.obs_names_make_unique()
    return mdata


@pytest.fixture
def adjacency_matrix_var(mdata_var) -> csr_array:
    """Minimal adjacency matrix for mudata object with no connections"""

    return csr_array(np.zeros(shape=(mdata_var.n_vars, mdata_var.n_vars)))


@pytest.fixture
def adjacency_matrix_obs(mdata_obs) -> csr_array:
    """Minimal adjacency matrix for mudata object with no connections"""

    return csr_array(np.zeros(shape=(mdata_obs.n_obs, mdata_obs.n_obs)))


@pytest.fixture
def mdata_with_varp(mdata_var: md.MuData, adjacency_matrix_var: csr_array) -> md.MuData:
    """Create mdata with varp mapping"""
    _mdata = mdata_var.copy()
    _mdata.varp["link"] = adjacency_matrix_var

    return _mdata


@pytest.fixture
def mdata_with_obsp(mdata_obs: md.MuData, adjacency_matrix_obs: csr_array) -> md.MuData:
    """Create mdata with varp mapping"""
    _mdata = mdata_obs.copy()
    _mdata.obsp["link"] = adjacency_matrix_obs

    return _mdata


class TestLinkSchema:
    """Test LinkSchema"""

    @pytest.mark.parametrize("axis_input", [{"axis": "obs"}, {"axis": "var"}])
    @pytest.mark.parametrize(
        "semantics_input",
        [
            {"semantics": "aggregates_to"},
            {"semantics": None},
            {},
        ],
        ids=("complete", "none_semantics", "missing_semantics"),
    )
    def test_linkschema_validate__succeeds(self, axis_input, semantics_input) -> None:
        LinkSchema.model_validate({**axis_input, **semantics_input})


class TestMuLinkSchema:
    """Test MuLinkSchema"""

    @pytest.fixture(
        params=[
            {"axis": "var", "semantics": "maps_to"},
            {"axis": "var", "semantics": None},
        ]
    )
    def correct_link_schema(self, request):
        """Correct schema"""
        return request.param

    @pytest.fixture
    def link(self, correct_link_schema) -> dict:
        return LinkSchema.model_validate(correct_link_schema).model_dump(mode="python")

    @pytest.fixture
    def links(self, link) -> dict[str, dict]:
        return {"link": link}

    @pytest.fixture
    def schema(self, links) -> MuLinkSchema:
        return MuLinkSchema(version=MULINK_SCHEMA_VERSION, links=links)

    def test_mulinkschema_dict_access(self, schema, correct_link_schema) -> None:
        assert set(schema.keys()) == {"link"}
        assert "link" in schema
        assert schema["link"] == LinkSchema(**correct_link_schema)

    @pytest.mark.parametrize("axis", ["obs", "var"])
    @pytest.mark.parametrize("semantics", ["maps_to", "aggregates_to", None])
    def test_mulinkschema_add_link__succeeds(self, schema, axis, semantics) -> None:
        schema.add_link(key="new_link", link=LinkSchema(axis=axis, semantics=semantics))

        assert schema["new_link"].axis == axis
        assert schema["new_link"].semantics == semantics

    @pytest.mark.parametrize("axis", ["obs", "var"])
    def test_mulinkschema_add_link__fails_redundant_key(self, schema, axis) -> None:
        with pytest.raises(ValueError, match="already taken"):
            schema.add_link(key="link", link=LinkSchema(axis=axis))

    @pytest.mark.parametrize("axis", ["var", "obs"], ids=["var", "obs"])
    def test_validate_pkeys_exist__succeeds(self, schema, axis, request) -> None:
        mdata = request.getfixturevalue(f"mdata_with_{axis}p")
        schema.validate_pkeys_exist(mdata)

    def test_validate_pkeys_exist__obs_axis(self, mdata_with_obsp) -> None:

        schema = MuLinkSchema(links={"link": LinkSchema(axis="obs"), "missing_key": LinkSchema(axis="obs")})

        with pytest.raises(KeyError, match=r"missing_key.*mdata\.obsp"):
            schema.validate_pkeys_exist(mdata_with_obsp)

    @pytest.mark.parametrize("axis", ["var"])
    def test_validate_pkeys_exist__fails_missing_pkey(self, mdata_with_varp, axis) -> None:
        schema = MuLinkSchema(links={"missing_key": LinkSchema(axis=axis)})

        with pytest.raises(KeyError, match="missing_key"):
            schema.validate_pkeys_exist(mdata_with_varp)

    @pytest.mark.parametrize(
        "version",
        ["0", "0-0", "0-0-1a", "0-01-0", "1.0.0"],
        ids=("model-only", "model-revision-only", "added-suffix", "prefix-zero", "dotted-version"),
    )
    def test_mulinkschema_validate__fails_incorrect_version(self, version: str, links) -> None:
        """Raise ValidationError when incorrect versions are passed"""

        with pytest.raises(ValidationError):
            MuLinkSchema.model_validate({"version": version, "links": links})

    @pytest.mark.parametrize(
        "version",
        ["2-0-0", "1-1-0", "1-0-1", "0-0-1"],
        ids=("newer-model", "newer-revision", "newer-addition", "older"),
    )
    def test_mulinkschema_from_mudata__fails_unsupported_version(self, version: str, mdata_with_varp, links) -> None:
        """Reject well-formed but unknown schema versions instead of interpreting them with the current model"""
        mdata = mdata_with_varp.copy()
        mdata.uns[MuLinkSchema._MULINK_KEY] = {"version": version, "links": links}

        with pytest.raises(ValidationError, match="Unsupported mulink schema version"):
            MuLinkSchema.from_mudata(mdata)

    def test_mulinkschema_validate__fails_single_link(self, link: LinkSchema) -> None:
        """Raise ValidationError when only a single link is passed"""

        with pytest.raises(ValidationError):
            MuLinkSchema.model_validate({"version": MULINK_SCHEMA_VERSION, "links": link})

    @pytest.mark.parametrize("axis", ["var", "obs"], ids=["var", "obs"])
    def test_mulinkschema_from_mudata__succeeds(self, request, axis, links) -> None:
        mdata = request.getfixturevalue(f"mdata_with_{axis}p")

        schema = MuLinkSchema(version=MULINK_SCHEMA_VERSION, links=links)
        mdata.uns["mulink"] = schema.model_dump(mode="python")

        inferred_schema = MuLinkSchema.from_mudata(mdata)

        assert schema == inferred_schema

    @pytest.mark.parametrize("axis", ["var", "obs"], ids=["var", "obs"])
    def test_mulinkschema_from_mudata__missing_key(self, axis, request) -> None:
        """No mulink metadata available"""
        mdata = request.getfixturevalue(f"mdata_with_{axis}p")

        with pytest.raises(KeyError, match="key does not exist"):
            MuLinkSchema.from_mudata(mdata)

    @pytest.mark.parametrize(
        "link_metadata",
        [
            "incorrect_schema",
            {"key": "incorrect_schema"},
            {"version": "1.0.0", "links": {"link": {}}},
            {"version": MULINK_SCHEMA_VERSION, "links": [{"key": "link"}]},
        ],
        ids=("string", "incorrect-dict", "wrong-version-schema", "list-of-links"),
    )
    def test_mulinkschema_from_mudata__validation_fails(self, mdata_with_varp, link_metadata) -> None:
        """No mulink metadata available"""

        mdata = mdata_with_varp.copy()
        mdata.uns[MuLinkSchema._MULINK_KEY] = link_metadata

        with pytest.raises(ValidationError):
            MuLinkSchema.from_mudata(mdata)

    def test_mulinkschema_to_mudata(self, mdata_with_varp, links) -> None:
        """Round trip test"""
        mdata = mdata_with_varp.copy()
        schema = MuLinkSchema(version=MULINK_SCHEMA_VERSION, links=links)

        schema.to_mudata(mdata)

        new_schema = MuLinkSchema.from_mudata(mdata)

        assert schema == new_schema

    def test_mulinkschema_io(self, tmp_path, mdata_with_varp, links) -> None:
        """Test IO"""
        mdata = mdata_with_varp.copy()
        schema = MuLinkSchema(version=MULINK_SCHEMA_VERSION, links=links)
        write_path = tmp_path / "test.h5mu"

        schema.to_mudata(mdata)

        mdata.write_h5mu(write_path)

        new_mdata = md.read_h5mu(write_path)
        new_schema = MuLinkSchema.from_mudata(new_mdata)
        assert schema == new_schema
