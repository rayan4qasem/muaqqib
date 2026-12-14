"""Versioned prompt files (README section 6, "Note on prompts").

Each prompt lives in ``<name>.<version>.md`` next to this module. Eval results record
the prompt's name, version and content hash, so a score change can always be traced
to the exact prompt text that produced it.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from importlib import resources
from typing import Final

_VERSION: Final = re.compile(r"^v\d+$")
_NAME: Final = re.compile(r"^[a-z][a-z_]*$")


@dataclass(frozen=True, slots=True)
class Prompt:
    """A prompt's text and the identity eval results are tied to."""

    name: str
    version: str
    text: str

    @property
    def sha256(self) -> str:
        """First 12 hex digits of the text's SHA-256, to catch unversioned edits."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:12]

    @property
    def ref(self) -> str:
        """A compact identifier such as ``extract.v1@3f9a0c1d2e4b``."""
        return f"{self.name}.{self.version}@{self.sha256}"


def available_versions(name: str) -> list[str]:
    """Return the versions of prompt ``name``, oldest first."""
    files = resources.files(__package__)
    versions = [
        entry.name.removeprefix(f"{name}.").removesuffix(".md")
        for entry in files.iterdir()
        if entry.name.startswith(f"{name}.v") and entry.name.endswith(".md")
    ]
    return sorted(versions, key=lambda version: int(version[1:]))


def load_prompt(name: str, version: str | None = None) -> Prompt:
    """Load a prompt by name, defaulting to its latest version.

    Raises:
        ValueError: If the name or version is malformed.
        FileNotFoundError: If no such prompt file exists.

    Example:
        >>> load_prompt("extract", "v1").ref.startswith("extract.v1@")
        True
    """
    if not _NAME.match(name):
        msg = f"invalid prompt name {name!r}"
        raise ValueError(msg)
    if version is None:
        versions = available_versions(name)
        if not versions:
            msg = f"no prompt files for {name!r}"
            raise FileNotFoundError(msg)
        version = versions[-1]
    if not _VERSION.match(version):
        msg = f"invalid prompt version {version!r}"
        raise ValueError(msg)
    resource = resources.files(__package__).joinpath(f"{name}.{version}.md")
    if not resource.is_file():
        msg = f"no prompt file {name}.{version}.md"
        raise FileNotFoundError(msg)
    return Prompt(name, version, resource.read_text(encoding="utf-8"))
