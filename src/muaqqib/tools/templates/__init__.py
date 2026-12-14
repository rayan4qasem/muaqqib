"""Versioned reply templates, loaded like the prompts in :mod:`muaqqib.agent.prompts`.

Each template lives in ``<name>.<version>.txt``. A draft records the template's
name, version and content hash, so any wording change is traceable.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import resources


@dataclass(frozen=True, slots=True)
class Template:
    """A reply template and the identity drafts are tied to."""

    name: str
    version: str
    text: str

    @property
    def ref(self) -> str:
        """A compact identifier such as ``reply_submission.v1@3f9a0c1d2e4b``."""
        digest = hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:12]
        return f"{self.name}.{self.version}@{digest}"


def load_template(name: str, version: str = "v1") -> Template:
    """Load a template file shipped with the package.

    Raises:
        FileNotFoundError: If no such template exists.
    """
    resource = resources.files(__package__).joinpath(f"{name}.{version}.txt")
    if not resource.is_file():
        msg = f"no template file {name}.{version}.txt"
        raise FileNotFoundError(msg)
    return Template(name, version, resource.read_text(encoding="utf-8"))
