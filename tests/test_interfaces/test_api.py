import base64
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import SecretStr

from muaqqib.api import create_app
from muaqqib.config import Settings
from muaqqib.llm import LLMError, LLMRequest
from muaqqib.storage.db import Store
from tests.fakes import LETTER, NATIONAL_ID, FakeClient, as_json, payload_dict, validated_letter

SAMPLE = Path(__file__).resolve().parents[2] / "examples" / "sample_letter.txt"


def test_health_and_process_then_read_back(settings: Settings, store: Store) -> None:
    client = TestClient(create_app(settings, store))
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["model_available"] is False

    response = client.post("/process", json={"text": LETTER, "signatory": "مدير المؤسسة"})
    assert response.status_code == 200
    report = response.json()
    assert report["outcome"] == "completed"
    assert "مدير المؤسسة" in report["reply"]["body"]

    assert [d["act_by"] for d in client.get("/deadlines").json()] == ["2025-12-21"]
    assert client.get("/deadlines", params={"upcoming_from": "2026-01-01"}).json() == []
    runs = client.get("/runs").json()
    assert runs[0]["run_id"] == report["run_id"]
    assert client.get(f"/runs/{report['run_id']}").json()["outcome"] == "completed"
    assert client.get("/runs/missing").status_code == 404


def test_base64_upload_and_extract(settings: Settings, store: Store) -> None:
    client = TestClient(create_app(settings, store))
    encoded = base64.b64encode(SAMPLE.read_bytes()).decode()
    body = {"content_base64": encoded, "filename": "sample_letter.txt"}
    extracted = client.post("/extract", json=body)
    assert extracted.status_code == 200
    assert extracted.json()["source"]["name"] == "sample_letter.txt"


def test_bad_requests(settings: Settings, store: Store) -> None:
    client = TestClient(create_app(settings, store))
    assert client.post("/process", json={}).status_code == 422
    assert client.post("/process", json={"text": "x", "content_base64": "eA=="}).status_code == 422
    assert client.post("/process", json={"content_base64": "%%%"}).status_code == 400
    assert client.post("/process", json={"text": "   "}).status_code == 400
    keyless = client.post("/process", json={"text": LETTER, "use_model": True})
    assert keyless.status_code == 400
    scan = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 16).decode()
    no_ocr = client.post("/extract", json={"content_base64": scan, "use_model": True})
    assert no_ocr.status_code == 400


def test_tools_endpoints(settings: Settings, store: Store) -> None:
    client = TestClient(create_app(settings, store))
    tools = client.get("/tools").json()
    assert [t["name"] for t in tools] == [
        "file_document",
        "create_deadline",
        "build_checklist",
        "draft_reply",
        "escalate",
    ]
    document = validated_letter().model_dump(mode="json")
    filed = client.post("/tools/file_document", json={"document": document})
    assert filed.status_code == 200
    assert filed.json()["category"] == "official_request/missing_documents"
    escalated = client.post(
        "/tools/escalate", json={"document": document, "reasons": [f"ID {NATIONAL_ID}"]}
    )
    assert NATIONAL_ID not in escalated.text
    assert client.post("/tools/file_document", json={"document": {}}).status_code == 422
    wrong_index = client.post(
        "/tools/create_deadline", json={"document": document, "deadline_index": 4}
    )
    assert wrong_index.status_code == 400
    assert client.post("/tools/nonexistent", json={}).status_code == 422


def test_model_path_with_a_recorded_client(settings: Settings, store: Store) -> None:
    fake = FakeClient(answers=[as_json(payload_dict()), as_json(payload_dict())])
    client = TestClient(create_app(settings, store, client=fake))
    assert client.get("/health").json()["model_available"] is True
    report = client.post("/process", json={"text": LETTER}).json()
    assert report["trace"]["totals"]["llm_calls"] == 1
    bad = TestClient(create_app(settings, store, client=FakeClient(answers=["{", "{"])))
    assert bad.post("/extract", json={"text": LETTER}).status_code == 422


def test_default_app_uses_settings_store(settings: Settings) -> None:
    client = TestClient(create_app(settings))
    assert client.post("/process", json={"text": LETTER}).status_code == 200
    assert Store(settings.db_path).recent_runs()


def test_model_failure_while_reading_a_scan_is_a_422(settings: Settings, store: Store) -> None:
    def overloaded(_request: LLMRequest) -> str:
        msg = "overloaded"
        raise LLMError(msg)

    client = TestClient(create_app(settings, store, client=FakeClient(responder=overloaded)))
    scan = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 16).decode()
    response = client.post("/extract", json={"content_base64": scan, "filename": "scan.png"})
    assert response.status_code == 422
    assert "overloaded" in response.json()["detail"]


def test_token_protects_everything_but_health(settings: Settings, store: Store) -> None:
    locked = settings.model_copy(update={"api_token": SecretStr("s3cret-token")})
    client = TestClient(create_app(locked, store))
    assert client.get("/health").status_code == 200
    for method, path in [("get", "/runs"), ("get", "/deadlines"), ("get", "/tools")]:
        assert getattr(client, method)(path).status_code == 401
    assert client.post("/process", json={"text": LETTER}).status_code == 401
    wrong = {"Authorization": "Bearer wrong"}
    assert client.get("/runs", headers=wrong).status_code == 401
    assert client.get("/runs", headers={"Authorization": "Basic s3cret-token"}).status_code == 401
    good = {"Authorization": "Bearer s3cret-token"}
    assert client.post("/process", json={"text": LETTER}, headers=good).status_code == 200
    assert len(client.get("/runs", headers=good).json()) == 1
