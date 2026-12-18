"""Render a text letter to a PNG "scan" or a PDF with headless Chromium.

Chromium shapes Arabic correctly and needs no Python imaging dependency. Scan
degradation (blur, skew, noise, faded ink, low resolution) is done in CSS and SVG,
so every degraded image is reproducible from its parameters.

Layouts change where the same text sits on the page, so one label fits every
rendering of a letter (see :data:`LAYOUTS`): ``plain`` (one column, the original
generator's look), ``two_column`` (number and dates beside the letterhead),
``table`` (``label: value`` lines in a ruled table), ``letterhead`` (an emblem,
coloured rules and a round stamp over the signature), ``signature`` (a pen
signature drawn across the signer's name) and ``photo`` (a phone photo of the
page: tilted in perspective, unevenly lit, on a desk).

Usage::

    uv run python evals/render.py examples/sample_letter.txt --png out.png --pdf out.pdf
    uv run python evals/render.py letter.txt --png out.png --layout photo

Needs a Chromium or Chrome binary: ``--chromium PATH`` or the ``CHROMIUM`` variable.
The page uses the Noto Naskh Arabic font when installed (fonts-noto-core on Debian).
"""

from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final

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


LAYOUTS: Final = ("plain", "two_column", "table", "letterhead", "signature", "photo")
"""Page layouts :func:`letter_html` can draw; ``plain`` is the original one."""

# Header lines that sit beside the letterhead in a two-column header.
_SIDE_LABELS: Final = re.compile(r"^(الرقم|التاريخ|الموافق|المرفقات)\s*:")
# A short label, a colon, then a value: a row in a table-style letter.
_FIELD_LINE: Final = re.compile(r"^([^:،.]{2,32}?)\s*:\s*(\S.*)$")

_NOISE: Final = (
    '<svg class="noise" xmlns="http://www.w3.org/2000/svg">'
    '<filter id="n"><feTurbulence type="fractalNoise" baseFrequency="0.9" '
    'numOctaves="2" seed="7"/><feColorMatrix type="saturate" values="0"/></filter>'
    '<rect width="100%" height="100%" filter="url(#n)"/></svg>'
)
# A made-up emblem: a ring around an eight-pointed star. No real organisation's mark.
_EMBLEM: Final = (
    '<svg class="emblem" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">'
    '<circle cx="50" cy="50" r="44" fill="none" stroke="#1f6f50" stroke-width="5"/>'
    '<polygon fill="#1f6f50" points="50,14 58,38 82,30 66,50 82,70 58,62 50,86 '
    '42,62 18,70 34,50 18,30 42,38"/></svg>'
)
_STAMP: Final = (
    '<svg class="stamp" viewBox="0 0 160 160" xmlns="http://www.w3.org/2000/svg">'
    '<g fill="none" stroke="#2a4fa8" stroke-width="4">'
    '<circle cx="80" cy="80" r="72"/><circle cx="80" cy="80" r="52"/></g>'
    '<text x="80" y="88" font-size="22" text-anchor="middle" fill="#2a4fa8" '
    'font-family="Noto Naskh Arabic, serif">صادر</text></svg>'
)
_SIGNATURE: Final = (
    '<svg class="signature" viewBox="0 0 220 80" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M8 58 C 30 6, 52 6, 46 44 S 70 74, 92 30 S 120 8, 128 46 '
    'C 134 70, 150 64, 162 36 S 196 18, 214 40" fill="none" stroke="#1b2f86" '
    'stroke-width="3.2" stroke-linecap="round"/></svg>'
)


def _line(text: str, css: str = "line") -> str:
    return f'<div class="{css}">{html.escape(text) or "&nbsp;"}</div>'


def _split_header(lines: list[str]) -> tuple[list[str], list[str]]:
    """The letterhead (lines up to the first blank line) and the rest."""
    for index, line in enumerate(lines):
        if not line.strip():
            return lines[:index], lines[index:]
    return lines, []


def _two_column(lines: list[str]) -> str:
    head, rest = _split_header(lines)
    side = [line for line in head if _SIDE_LABELS.match(line)]
    main = [line for line in head if not _SIDE_LABELS.match(line)]
    subject = [line for line in main if line.startswith("الموضوع")]
    main = [line for line in main if not line.startswith("الموضوع")]
    columns = (
        '<div class="cols"><div class="col">'
        + "".join(_line(line) for line in main)
        + '</div><div class="col side">'
        + "".join(_line(line) for line in side)
        + "</div></div>"
    )
    return columns + "".join(_line(line) for line in subject + rest)


def _table(lines: list[str]) -> str:
    out: list[str] = []
    rows: list[str] = []

    def flush() -> None:
        if rows:
            out.append('<table class="fields">' + "".join(rows) + "</table>")
            rows.clear()

    for line in lines:
        match = _FIELD_LINE.match(line.strip())
        if match is None:
            flush()
            out.append(_line(line))
            continue
        label, value = (html.escape(part) for part in match.groups())
        rows.append(f'<tr><th class="line">{label}</th><td class="line">{value}</td></tr>')
    flush()
    return "".join(out)


def _with_signature(lines: list[str], overlay: str) -> str:
    """Wrap the last two non-empty lines (title and signer) with ``overlay`` over them."""
    filled = [index for index, line in enumerate(lines) if line.strip()]
    if len(filled) < 2:
        return "".join(_line(line) for line in lines)
    cut = filled[-2]
    sign = "".join(_line(line) for line in lines[cut:])
    return "".join(_line(line) for line in lines[:cut]) + f'<div class="sign">{sign}{overlay}</div>'


def _letterhead(lines: list[str]) -> str:
    head, rest = _split_header(lines)
    top = '<div class="band">' + _EMBLEM + "</div>"
    return (
        top
        + "".join(_line(line) for line in head)
        + '<div class="rule"></div>'
        + _with_signature(rest, _STAMP)
        + '<div class="foot">هاتف ٠١١٤٠٠٠٠٠٠ · ص.ب ١٠٠٠ · الرياض</div>'
    )


_LAYOUT_CSS: Final = {
    "two_column": """
.cols { display: flex; justify-content: space-between; gap: 24px; margin-bottom: 4px; }
.col.side { text-align: left; }""",
    "table": """
table.fields { border-collapse: collapse; margin: 6px 0; width: 100%; }
table.fields th, table.fields td { border: 1px solid #555; padding: 1px 10px;
  text-align: right; font-weight: normal; }
table.fields th { width: 34%; background: #eee; }""",
    "letterhead": """
.band { border-bottom: 6px solid #1f6f50; margin: -40px -72px 14px; padding: 6px 72px;
  display: flex; justify-content: flex-end; background: #f3f8f5; }
.emblem { width: 70px; height: 70px; }
.rule { border-top: 2px solid #c9a227; margin: 8px 0 10px; }
.sign { position: relative; }
.stamp { position: absolute; right: 100px; top: -34px; width: 150px; height: 150px;
  opacity: 0.55; transform: rotate(-14deg); }
.foot { position: absolute; bottom: 30px; left: 72px; right: 72px; font-size: 13px;
  border-top: 1px solid #1f6f50; text-align: center; color: #1f6f50; }""",
    "signature": """
.sign { position: relative; }
.signature { position: absolute; right: 20px; top: 6px; width: 230px; height: 84px;
  opacity: 0.85; }""",
    "photo": """
body { background: #6d5a46; }
.stage { width: 794px; height: 1123px; perspective: 1400px; overflow: hidden;
  background: radial-gradient(circle at 30% 20%, #8a735b, #4b3c2d); }
.stage .page { transform: translate(18px, 26px) scale(0.93) rotateX(5deg) rotateY(-4deg)
  rotate(var(--rot)); box-shadow: 0 18px 40px rgba(0,0,0,0.55); background: #fbf8f1; }
.light { position: absolute; inset: 0; pointer-events: none; mix-blend-mode: multiply;
  background: linear-gradient(115deg, rgba(255,255,255,0) 35%, rgba(60,50,40,0.28) 100%),
    radial-gradient(circle at 75% 15%, rgba(255,255,255,0) 30%, rgba(70,60,50,0.22) 90%); }""",
}


def letter_html(text: str, degradation: Degradation = Degradation(), layout: str = "plain") -> str:
    """Lay a plain-text letter out as an RTL A4 page in one of :data:`LAYOUTS`.

    Raises:
        ValueError: If ``layout`` is not one of :data:`LAYOUTS`.
    """
    if layout not in LAYOUTS:
        msg = f"unknown layout {layout!r}; choose from {', '.join(LAYOUTS)}"
        raise ValueError(msg)
    lines = text.splitlines()
    if layout == "two_column":
        body = _two_column(lines)
    elif layout == "table":
        body = _table(lines)
    elif layout == "letterhead":
        body = _letterhead(lines)
    elif layout == "signature":
        body = _with_signature(lines, _SIGNATURE)
    else:
        body = "\n".join(_line(line) for line in lines)
    noise = _NOISE if degradation.noise > 0 else ""
    light = '<div class="light"></div>' if layout == "photo" else ""
    page = f'<div class="page">\n{body}\n{noise}{light}\n</div>'
    if layout == "photo":
        page = f'<div class="stage">{page}</div>'
    rotate = (
        f"--rot: {degradation.rotate_deg}deg;"
        if layout == "photo"
        else f"transform: rotate({degradation.rotate_deg}deg);"
    )
    extra = _LAYOUT_CSS.get(layout, "")
    return f"""<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 0; }}
html, body {{ margin: 0; background: #fff; }}
.page {{ width: {PAGE_WIDTH}px; height: {PAGE_HEIGHT}px; box-sizing: border-box;
  padding: 64px 72px; position: relative; overflow: hidden;
  font-family: 'Noto Naskh Arabic', 'DejaVu Sans', serif; font-size: 17px;
  line-height: 1.75; color: {degradation.ink};
  {rotate}
  filter: blur({degradation.blur_px}px); }}
.line {{ unicode-bidi: plaintext; white-space: pre-wrap; }}
.noise {{ position: absolute; inset: 0; width: 100%; height: 100%;
  opacity: {degradation.noise}; mix-blend-mode: multiply; pointer-events: none; }}{extra}
</style></head><body>{page}</body></html>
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


def render(  # noqa: PLR0913 - keyword-only rendering options
    text: str,
    *,
    png: Path | None = None,
    pdf: Path | None = None,
    degradation: Degradation = Degradation(),
    chromium: str | None = None,
    layout: str = "plain",
) -> None:
    """Render ``text`` to a PNG screenshot and/or a PDF in one of :data:`LAYOUTS`."""
    executable = find_chromium(chromium)
    with tempfile.TemporaryDirectory(prefix="muaqqib-render-") as tmp:
        page = Path(tmp) / "letter.html"
        page.write_text(letter_html(text, degradation, layout), encoding="utf-8")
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
    parser.add_argument("--layout", choices=LAYOUTS, default="plain")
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
        layout=args.layout,
    )


if __name__ == "__main__":
    main()
