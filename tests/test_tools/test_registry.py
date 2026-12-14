from muaqqib.schemas.decision import ToolName
from muaqqib.tools.file_document import FileDocumentArgs, FilingRecord
from muaqqib.tools.registry import REGISTRY, call_tool
from tests.fakes import validated_letter


def test_every_tool_is_registered_with_json_schemas() -> None:
    assert set(REGISTRY) == set(ToolName)
    for spec in REGISTRY.values():
        assert "document" in spec.args_model.model_json_schema()["properties"]
        assert spec.result_model.model_json_schema()["type"] == "object"
        assert spec.description


def test_call_with_a_model_or_with_plain_data() -> None:
    doc = validated_letter()
    direct = call_tool(ToolName.FILE_DOCUMENT, FileDocumentArgs(document=doc))
    assert direct.ok
    assert isinstance(direct.result, FilingRecord)
    assert direct.summary is not None
    assert direct.summary.startswith("filed under 1447/")
    from_json = call_tool(ToolName.FILE_DOCUMENT, {"document": doc.model_dump(mode="json")})
    assert from_json.result == direct.result


def test_invalid_arguments_and_tool_errors_come_back_as_outcomes() -> None:
    bad = call_tool(ToolName.CREATE_DEADLINE, {"document": {"nonsense": True}})
    assert not bad.ok
    assert bad.result is None
    assert bad.error is not None
    assert bad.error.startswith("invalid arguments:")
    missing = call_tool(
        ToolName.CREATE_DEADLINE, {"document": validated_letter(deadlines=[]), "deadline_index": 0}
    )
    assert missing.error == "document has 0 deadline(s); no index 0"
