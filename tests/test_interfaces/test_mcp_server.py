import asyncio
import os
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from muaqqib.config import Settings
from muaqqib.mcp_server import create_server
from muaqqib.storage.db import Store
from tests.fakes import IQAMA, LETTER, NATIONAL_ID, FakeClient, as_json, payload_dict

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "examples" / "sample_letter.txt"


def _with_client(
    settings: Settings, store: Store, body: Callable[[Client], Awaitable[None]], **kw: Any
) -> None:
    async def main() -> None:
        async with Client(create_server(settings, store, **kw)) as client:
            await body(client)

    asyncio.run(main())


def test_lists_the_agent_the_five_tools_and_helpers(settings: Settings, store: Store) -> None:
    async def body(client: Client) -> None:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == {
            "process_document",
            "extract_document",
            "file_document",
            "create_deadline",
            "build_checklist",
            "draft_reply",
            "escalate",
            "list_deadlines",
            "get_run",
            "convert_date",
            "validate_identifier",
        }
        assert tools["file_document"].annotations is not None
        assert tools["file_document"].annotations.read_only_hint is True
        assert "document" in tools["draft_reply"].input_schema["properties"]

    _with_client(settings, store, body)


def test_process_then_read_back_the_run_and_its_deadline(settings: Settings, store: Store) -> None:
    async def body(client: Client) -> None:
        result = await client.call_tool("process_document", {"path": str(SAMPLE)})
        assert not result.is_error
        report = result.structured_content
        assert report is not None
        assert report["outcome"] == "completed"
        assert report["reply"]["status"] == "draft"
        deadlines = await client.call_tool("list_deadlines", {"upcoming_from": "2025-12-01"})
        assert deadlines.structured_content is not None
        assert [d["act_by"] for d in deadlines.structured_content["result"]] == ["2025-12-21"]
        run = await client.call_tool("get_run", {"run_id": report["run_id"]})
        assert run.structured_content is not None
        assert run.structured_content["run_id"] == report["run_id"]
        missing = await client.call_tool("get_run", {"run_id": "nope"})
        assert missing.is_error

    _with_client(settings, store, body)


def test_extract_then_call_each_tool_on_its_own(settings: Settings, store: Store) -> None:
    async def body(client: Client) -> None:
        extracted = await client.call_tool("extract_document", {"text": LETTER})
        document = extracted.structured_content
        assert document is not None
        assert document["reference_number"] == "ت/٤٧/١٢٥٨"
        filed = await client.call_tool("file_document", {"document": document})
        assert filed.structured_content is not None
        assert filed.structured_content["category"] == "official_request/missing_documents"
        entry = await client.call_tool(
            "create_deadline", {"document": document, "needs_confirmation": True}
        )
        assert entry.structured_content is not None
        assert entry.structured_content["status"] == "needs_confirmation"
        checklist = await client.call_tool("build_checklist", {"document": document})
        assert checklist.structured_content is not None
        assert len(checklist.structured_content["items"]) >= 3
        draft = await client.call_tool(
            "draft_reply", {"document": document, "kind": "submission", "signatory": "المدير"}
        )
        assert draft.structured_content is not None
        assert "المدير" in draft.structured_content["body"]
        escalation = await client.call_tool(
            "escalate", {"document": document, "reasons": [f"owner ID {NATIONAL_ID} unreadable"]}
        )
        assert escalation.structured_content is not None
        assert NATIONAL_ID not in escalation.structured_content["summary"]
        no_reason = await client.call_tool("escalate", {"document": document, "reasons": []})
        assert no_reason.is_error
        bad_index = await client.call_tool(
            "create_deadline", {"document": document, "deadline_index": 5}
        )
        assert bad_index.is_error
        assert "no index 5" in str(bad_index.content)

    _with_client(settings, store, body)


def test_arabic_helpers(settings: Settings, store: Store) -> None:
    async def body(client: Client) -> None:
        hijri = await client.call_tool("convert_date", {"text": "١٤٤٧/٠٦/١٥هـ"})
        assert hijri.structured_content is not None
        assert hijri.structured_content["gregorian_earliest"] == "2025-12-06"
        assert hijri.structured_content["exact"] is True
        gregorian = await client.call_tool("convert_date", {"text": "2025-12-06"})
        assert gregorian.structured_content is not None
        assert gregorian.structured_content["hijri"] == "1447/06/15"
        assert (await client.call_tool("convert_date", {"text": "قريباً"})).is_error
        checks = await client.call_tool("validate_identifier", {"value": IQAMA})
        assert checks.structured_content is not None
        first = checks.structured_content["result"][0]
        assert (first["kind"], first["valid"]) == ("iqama", True)
        typo = await client.call_tool(
            "validate_identifier", {"value": NATIONAL_ID[:-1] + "0", "kind": "national_id"}
        )
        assert typo.structured_content is not None
        assert typo.structured_content["result"][0]["failure"] == "bad_checksum"

    _with_client(settings, store, body)


def test_input_errors_are_tool_errors(settings: Settings, store: Store, tmp_path: Path) -> None:
    async def body(client: Client) -> None:
        both = await client.call_tool("process_document", {"path": str(SAMPLE), "text": "نص"})
        assert both.is_error
        assert "exactly one" in str(both.content)
        missing = await client.call_tool("process_document", {"path": str(tmp_path / "x.pdf")})
        assert missing.is_error
        keyless = await client.call_tool("process_document", {"text": LETTER, "use_model": True})
        assert keyless.is_error
        assert "ANTHROPIC_API_KEY" in str(keyless.content)
        scan = tmp_path / "scan.png"
        scan.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 16)
        unreadable = await client.call_tool("extract_document", {"path": str(scan)})
        assert unreadable.is_error

    _with_client(settings, store, body)


def test_uses_claude_when_a_client_is_available(settings: Settings, store: Store) -> None:
    fake = FakeClient(answers=[as_json(payload_dict())])

    async def body(client: Client) -> None:
        result = await client.call_tool("process_document", {"text": LETTER})
        assert result.structured_content is not None
        assert result.structured_content["trace"]["totals"]["llm_calls"] == 1

    _with_client(settings, store, body, client=fake)


def test_real_stdio_client_against_the_installed_server(tmp_path: Path) -> None:
    """Launch the server as an MCP client would: a subprocess speaking stdio."""
    env = {
        "MUAQQIB_DB_PATH": str(tmp_path / "stdio.sqlite3"),
        "PATH": os.environ.get("PATH", ""),
    }
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "muaqqib.mcp_server"], env=env, cwd=str(tmp_path)
    )

    async def main() -> dict[str, Any]:
        async with Client(params) as client:
            result = await client.call_tool("process_document", {"path": str(SAMPLE)})
            assert result.structured_content is not None
            return dict(result.structured_content)

    report = asyncio.run(main())
    assert report["outcome"] == "completed"
    assert (tmp_path / "stdio.sqlite3").is_file()
