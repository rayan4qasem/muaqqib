"""Extraction with Claude and structured outputs, validated by Pydantic."""

from __future__ import annotations

import re
from typing import Final

from pydantic import ValidationError

from muaqqib.agent.prompts import Prompt, load_prompt
from muaqqib.extraction.base import ExtractionError, ExtractorOutput
from muaqqib.llm import LLMClient, LLMError, LLMRequest, Usage, text_block
from muaqqib.schemas.document import ExtractionPayload, structured_output_schema

MAX_RETRIES: Final = 1


_WRAPPER_TAG: Final = re.compile(r"<\s*/?\s*document\b[^>]*>", re.IGNORECASE)


def _document_turn(text: str) -> str:
    # A tag inside the document cannot open or close the wrapper, in any spelling.
    safe = _WRAPPER_TAG.sub(lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"), text)
    return f"<document>\n{safe}\n</document>\n\nExtract the fields from this document."


class ClaudeExtractor:
    """Extract with the versioned ``extract`` prompt and a strict JSON schema."""

    def __init__(
        self,
        client: LLMClient,
        model: str,
        prompt: Prompt | None = None,
        max_retries: int = MAX_RETRIES,
    ) -> None:
        """Use ``client`` and ``model``; defaults to the latest ``extract`` prompt."""
        self.client = client
        self.model = model
        self.prompt = prompt or load_prompt("extract")
        self.max_retries = max_retries
        self.schema = structured_output_schema(ExtractionPayload)

    @property
    def name(self) -> str:
        """Extractor label."""
        return "claude"

    def extract(self, text: str) -> ExtractorOutput:
        """Call the model, validate its JSON, and retry once with the errors.

        Raises:
            ExtractionError: If the call fails or the output never validates.
        """
        content = [text_block(_document_turn(text))]
        input_tokens = output_tokens = 0
        latency_ms = 0.0
        last_error = ""
        for attempt in range(self.max_retries + 1):
            request = LLMRequest(
                model=self.model,
                system=self.prompt.text,
                content=tuple(content),
                json_schema=self.schema,
                max_tokens=8_000,
                purpose="extract",
            )
            try:
                response = self.client.complete(request)
            except LLMError as exc:
                raise ExtractionError(str(exc), category="llm") from exc
            input_tokens += response.usage.input_tokens
            output_tokens += response.usage.output_tokens
            latency_ms += response.latency_ms
            try:
                payload = ExtractionPayload.model_validate_json(response.text)
            except ValidationError as exc:
                last_error = exc.json(include_url=False, include_context=False)
                content.append(
                    text_block(
                        "Your previous answer failed validation with these errors; "
                        f"answer again in the required format:\n{last_error}"
                    )
                )
                continue
            return ExtractorOutput(
                payload=payload,
                usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
                latency_ms=latency_ms,
                calls=attempt + 1,
                retries=attempt,
                model=response.model,
                prompt=self.prompt.ref,
            )
        msg = f"model output failed schema validation: {last_error[:500]}"
        raise ExtractionError(msg, category="schema")
