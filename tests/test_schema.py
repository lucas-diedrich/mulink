"""Test mulink schema definition"""

import mudata as md
import pytest
from pydantic import ValidationError

import mulink
from mulink.schema import MULINK_SCHEMA_VERSION, LinkSchema, MuLinkSchema


@pytest.fixture(params=["var", "obs"])
def axis(request) -> str:
    """Linked axis"""
    return request.param


@pytest.fixture
def mdata(axis: str) -> md.MuData:
    """Minimal mudata object with a link matrix on the linked axis and no link metadata"""
    mdata = mulink.simulate.hierarchical_mudata(n_mod=2, axis=0 if axis == "var" else 1)
    del mdata.uns[MuLinkSchema._MULINK_KEY]
    return mdata


class TestLinkSchema:
    """Test LinkSchema"""

    @pytest.mark.parametrize(
        "semantics_input",
        [
            {"semantics": "aggregates_to"},
            {"semantics": None},
            {},
        ],
        ids=("complete", "none_semantics", "missing_semantics"),
    )
    def test_linkschema_validate__succeeds(self, axis, semantics_input) -> None:
        LinkSchema.model_validate({"axis": axis, **semantics_input})

    @pytest.mark.parametrize(
        "axis_input", [{"axis": "invalid"}, {"axis": 0}, {}], ids=("invalid", "integer", "missing")
    )
    def test_linkschema_validate__fails_incorrect_axis(self, axis_input) -> None:
        with pytest.raises(ValidationError, match="axis"):
            LinkSchema.model_validate(axis_input)


class TestMuLinkSchema:
    """Test MuLinkSchema"""

    @pytest.fixture
    def link(self, axis) -> dict:
        return {"axis": axis, "semantics": "maps_to"}

    @pytest.fixture
    def links(self, link) -> dict[str, dict]:
        return {"link": link}

    @pytest.fixture
    def schema(self, links) -> MuLinkSchema:
        return MuLinkSchema(version=MULINK_SCHEMA_VERSION, links=links)

    def test_mulinkschema_dict_access(self, schema, link) -> None:
        assert set(schema.keys()) == {"link"}
        assert "link" in schema
        assert schema["link"] == LinkSchema(**link)

    def test_mulinkschema_add_link__succeeds(self, schema, link) -> None:
        schema.add_link(key="new_link", link=LinkSchema(**link))

        assert schema["new_link"] == LinkSchema(**link)

    def test_mulinkschema_add_link__fails_redundant_key(self, schema, link) -> None:
        with pytest.raises(ValueError, match="already taken"):
            schema.add_link(key="link", link=LinkSchema(**link))

    def test_validate_pkeys__succeeds(self, schema, mdata) -> None:
        schema.validate_pkeys(mdata)

    def test_validate_pkeys__fails_missing_pkey(self, mdata, axis, link) -> None:
        schema = MuLinkSchema(links={"link": link, "missing_key": link})

        with pytest.raises(KeyError, match=rf"missing_key.*mdata\.{axis}p"):
            schema.validate_pkeys(mdata)

    def test_validate_pkeys__fails_wrong_axis(self, mdata, axis) -> None:
        # Create link that maps to wrong axis
        wrong_axis_link = {"axis": "var" if axis == "obs" else "obs", "semantics": "maps_to"}

        schema = MuLinkSchema(links={"link": LinkSchema(**wrong_axis_link)})

        with pytest.raises(ValueError, match="Link `link` maps to axis"):
            schema.validate_pkeys(mdata)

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
    def test_mulinkschema_from_mudata__fails_unsupported_version(self, version: str, mdata, links) -> None:
        """Reject well-formed but unknown schema versions instead of interpreting them with the current model"""
        mdata.uns[MuLinkSchema._MULINK_KEY] = {"version": version, "links": links}

        with pytest.raises(ValidationError, match="Unsupported mulink schema version"):
            MuLinkSchema.from_mudata(mdata)

    def test_mulinkschema_validate__fails_single_link(self, link: LinkSchema) -> None:
        """Raise ValidationError when only a single link is passed"""

        with pytest.raises(ValidationError):
            MuLinkSchema.model_validate({"version": MULINK_SCHEMA_VERSION, "links": link})

    def test_mulinkschema_from_mudata__missing_key(self, mdata) -> None:
        """No mulink metadata available"""

        with pytest.raises(KeyError, match="key does not exist"):
            MuLinkSchema.from_mudata(mdata)

    @pytest.mark.parametrize(
        "link_metadata",
        [
            "incorrect_schema",
            {"key": "incorrect_schema"},
            {"version": "1.0.0", "links": {"link": {"axis": "var"}}},
            {"version": MULINK_SCHEMA_VERSION, "links": [{"key": "link"}]},
        ],
        ids=("string", "incorrect-dict", "wrong-version-schema", "list-of-links"),
    )
    def test_mulinkschema_from_mudata__validation_fails(self, mdata, link_metadata) -> None:
        """No mulink metadata available"""

        mdata.uns[MuLinkSchema._MULINK_KEY] = link_metadata

        with pytest.raises(ValidationError):
            MuLinkSchema.from_mudata(mdata)

    def test_mulinkschema_to_mudata(self, mdata, links) -> None:
        """Round trip test"""
        schema = MuLinkSchema(version=MULINK_SCHEMA_VERSION, links=links)

        schema.to_mudata(mdata)

        new_schema = MuLinkSchema.from_mudata(mdata)

        assert schema == new_schema

    @pytest.mark.parametrize("semantics", ["maps_to", None])
    def test_mulinkschema_io(self, tmp_path, mdata, axis, semantics) -> None:
        """Test IO"""
        schema = MuLinkSchema(links={"link": LinkSchema(axis=axis, semantics=semantics)})
        write_path = tmp_path / "test.h5mu"

        schema.to_mudata(mdata)

        mdata.write_h5mu(write_path)

        new_mdata = md.read_h5mu(write_path)
        new_schema = MuLinkSchema.from_mudata(new_mdata)
        assert schema == new_schema
