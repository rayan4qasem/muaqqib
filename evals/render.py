"""Render a text letter to a PNG "scan" or a PDF with headless Chromium.

Chromium shapes Arabic correctly and needs no Python imaging dependency. Scan
degradation (blur, skew, noise, faded ink, low resolution) is done in CSS and SVG,
so every degraded image is reproducible from its parameters.

Usage::

    uv run python evals/render.py examples/sample_letter.txt --png out.png --pdf out.pdf

Needs a Chromium or Chrome binary: ``--chromium PATH`` or the ``CHROMIUM`` variable.
The page uses the Noto Naskh Arabic font when installed (fonts-noto-core on Debian).
"""

from __future__ import annotations

import argparse
import html
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

PAGE_WIDTH = 794  # A4 at 96 dpi
PAGE_HEIGHT = 1123
_CANDIDATES = ("chromium", "chromium-browser", "google-chrome", "/opt/pw-browsers/chromium")


@dataclass(frozen=True, slots=True)
class Degradation:
    """How badly a scan is damaged. The defaults are a clean scan."""

    blur_px: float = 0.0
    rotate_deg: float = 0.0
    noise: float = 0.0
    """Opacity of the speckle overlay, 0 to 1."""
    ink: str = "#111"
    """Text colour; a grey such as #777 imitates a faded print."""
    scale: float = 1.0
    """Device scale factor: 0.6 is roughly a 100 dpi scan, 1.5 roughly 150 dpi."""

    @property
    def is_clean(self) -> bool:
        """True when nothing is degraded."""
        return self == Degradation(scale=self.scale)


def find_chromium(explicit: str | None = None) -> str:
    """Return a Chromium executable path.

    Raises:
        FileNotFoundError: If none is found.
    """
    for candidate in (explicit, os.environ.get("CHROMIUM"), *_CANDIDATES):
        if candidate and (found := shutil.which(candidate)):
            return found
    msg = "no Chromium found; pass --chromium or set CHROMIUM"
    raise FileNotFoundError(msg)


def letter_html(text: str, degradation: Degradation = Degradation()) -> str:
    """Lay a plain-text letter out as an RTL A4 page."""
    lines = "\n".join(
        f'<div class="line">{html.escape(line) or "&nbsp;"}</div>' for line in text.splitlines()
    )
    noise = ""
    if degradation.noise > 0:
        noise = (
            '<svg class="noise" xmlns="http://www.w3.org/2000/svg">'
            '<filter id="n"><feTurbulence type="fractalNoise" baseFrequency="0.9" '
            'numOctaves="2" seed="7"/><feColorMatrix type="saturate" values="0"/></filter>'
            '<rect width="100%" height="100%" filter="url(#n)"/></svg>'
        )
    return f"""<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 0; }}
html, body {{ margin: 0; background: #fff; }}
.page {{ width: {PAGE_WIDTH}px; height: {PAGE_HEIGHT}px; box-sizing: border-box;
  padding: 64px 72px; position: relative; overflow: hidden;
  font-family: 'Noto Naskh Arabic', 'DejaVu Sans', serif; font-size: 17px;
  line-height: 1.75; color: {degradation.ink};
  transform: rotate({degradation.rotate_deg}deg);
  filter: blur({degradation.blur_px}px); }}
.line {{ unicode-bidi: plaintext; white-space: pre-wrap; }}
.noise {{ position: absolute; inset: 0; width: 100%; height: 100%;
  opacity: {degradation.noise}; mix-blend-mode: multiply; pointer-events: none; }}
</style></head><body><div class="page">
{lines}
{noise}
</div></body></html>
"""


def _chromium(chromium: str, page: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603 - fixed argv, no shell
        [
            chromium,
            "--headless",
            "--no-sandbox",
            "--disable-gpu",
            "--hide-scrollbars",
            "--disable-component-update",
            *args,
            page.as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )


def render(
    text: str,
    *,
    png: Path | None = None,
    pdf: Path | None = None,
    degradation: Degradation = Degradation(),
    chromium: str | None = None,
) -> None:
    """Render ``text`` to a PNG screenshot and/or a PDF."""
    executable = find_chromium(chromium)
    with tempfile.TemporaryDirectory(prefix="muaqqib-render-") as tmp:
        page = Path(tmp) / "letter.html"
        page.write_text(letter_html(text, degradation), encoding="utf-8")
        if png is not None:
            _chromium(
                executable,
                page,
                f"--screenshot={png.resolve()}",
                f"--window-size={PAGE_WIDTH},{PAGE_HEIGHT}",
                f"--force-device-scale-factor={degradation.scale}",
            )
        if pdf is not None:
            _chromium(executable, page, f"--print-to-pdf={pdf.resolve()}", "--no-pdf-header-footer")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("--png", type=Path)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--chromium")
    parser.add_argument("--blur", type=float, default=0.0)
    parser.add_argument("--rotate", type=float, default=0.0)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    degradation = Degradation(
        blur_px=args.blur, rotate_deg=args.rotate, noise=args.noise, scale=args.scale
    )
    render(
        args.source.read_text(encoding="utf-8"),
        png=args.png,
        pdf=args.pdf,
        degradation=degradation,
        chromium=args.chromium,
    )


if __name__ == "__main__":
    main()
