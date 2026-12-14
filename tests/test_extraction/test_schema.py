from typing import Any

from muaqqib.schemas.document import ExtractionPayload, structured_output_schema
from tests.fakes import payload_dict


def _objects(node: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            found.append(node)
        for value in node.values():
            found.extend(_objects(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_objects(item))
    return found


def test_structured_output_schema_is_closed_and_fully_required() -> None:
    schema = structured_output_schema(ExtractionPayload)
    objects = _objects(schema)
    assert len(objects) >= 5  # payload, date, deadline, identifier, confidence
    for obj in objects:
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])
        assert "title" not in obj


def test_payload_round_trips_arabic() -> None:
    payload = ExtractionPayload.model_validate(payload_dict())
    assert payload.reference_number == "ت/٤٧/١٢٥٨"
    again = ExtractionPayload.model_validate_json(payload.model_dump_json())
    assert again == payload
