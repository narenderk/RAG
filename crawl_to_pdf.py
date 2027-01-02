"""Crawl a web page URL and save its extracted content as a PDF file."""

import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from fpdf import FPDF

OUTPUT_DIR = Path("pdfs")
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}
UNICODE_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "--",
    "\u2026": "...",
    "\u2022": "*",
    "\u00a0": " ",
}


def sanitize_text(text: str) -> str:
    """Normalize common Unicode characters so FPDF core fonts render cleanly."""
    for src, dst in UNICODE_REPLACEMENTS.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


def url_to_filename(url: str) -> str:
    """Build a safe PDF filename from a URL."""
    parsed = urlparse(url)
    raw_name = f"{parsed.netloc}{parsed.path}".strip("/")
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_name).strip("_")
    return f"{safe_name[:100] or 'webpage'}.pdf"


_HIDDEN_STYLE_PATTERN = re.compile(
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden|"
    r"opacity\s*:\s*0(?:\.0+)?(?:\s*;|$)|"
    r"font-size\s*:\s*0(?:px|pt|em|rem|%)?(?:\s*;|$))",
    flags=re.IGNORECASE,
)


def _is_hidden_element(tag) -> bool:
    """Return True if an HTML element appears visually hidden (defense against hidden prompt injection)."""
    if tag.attrs is None:
        return False
    if tag.has_attr("hidden"):
        return True
    if str(tag.get("aria-hidden", "")).strip().lower() == "true":
        return True
    style = str(tag.get("style", ""))
    return bool(style and _HIDDEN_STYLE_PATTERN.search(style))


def crawl_url(url: str) -> tuple[str, list[tuple[str, str]]]:
    """Fetch a web page and extract its title and structured text blocks."""
    response = requests.get(url, headers=HEADERS, timeout=20)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
        tag.decompose()
    for tag in list(soup.find_all(True)):
        if tag.parent is not None and _is_hidden_element(tag):
            tag.decompose()

    title = (
        soup.title.get_text(strip=True)
        if soup.title and soup.title.string
        else url
    )

    blocks: list[tuple[str, str]] = []
    for element in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre"]):
        text = element.get_text(" ", strip=True)
        if not text:
            continue
        blocks.append((element.name, text))

    # Fallback if the page doesn't use standard text tags
    if not blocks and soup.body:
        raw_text = soup.body.get_text("\n", strip=True)
        for line in raw_text.splitlines():
            line = line.strip()
            if line:
                blocks.append(("p", line))

    return title, blocks


def save_to_pdf(
    url: str,
    title: str,
    blocks: list[tuple[str, str]],
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Write extracted web page content to a PDF file inside output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / url_to_filename(url)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Title
    pdf.set_font("Helvetica", style="B", size=16)
    pdf.multi_cell(pdf.epw, 9, sanitize_text(title), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # Source URL
    pdf.set_font("Helvetica", style="I", size=9)
    pdf.set_text_color(80, 80, 80)
    pdf.multi_cell(pdf.epw, 6, sanitize_text(f"Source: {url}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    # Body content
    for tag, text in blocks:
        clean_text = sanitize_text(text)
        if tag == "h1":
            pdf.ln(3)
            pdf.set_font("Helvetica", style="B", size=15)
            pdf.multi_cell(pdf.epw, 8, clean_text, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif tag in {"h2", "h3", "h4"}:
            pdf.ln(2)
            pdf.set_font("Helvetica", style="B", size=12)
            pdf.multi_cell(pdf.epw, 7, clean_text, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif tag == "li":
            pdf.set_font("Helvetica", size=10)
            pdf.multi_cell(pdf.epw, 6, f"- {clean_text}", new_x="LMARGIN", new_y="NEXT")
        elif tag == "pre":
            pdf.set_font("Courier", size=9)
            pdf.multi_cell(pdf.epw, 5, clean_text, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        else:
            pdf.set_font("Helvetica", size=10)
            pdf.multi_cell(pdf.epw, 6, clean_text, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)

    pdf.output(str(output_path))
    return output_path


def crawl_and_save(url: str, output_dir: Path = OUTPUT_DIR) -> Path:
    """Crawl a URL and save the resulting PDF."""
    if not url.startswith(("http://", "https://")):
        url = f"https://{url}"

    title, blocks = crawl_url(url)
    return save_to_pdf(url, title, blocks, output_dir)


def main() -> None:
    urls = sys.argv[1:]
    if not urls:
        entered = input("Enter web page URL: ").strip()
        if not entered:
            print("No URL provided.")
            sys.exit(1)
        urls = [entered]

    for url in urls:
        try:
            pdf_path = crawl_and_save(url)
            print(f"Saved: {pdf_path}")
        except Exception as exc:
            print(f"Failed for {url}: {exc}")


if __name__ == "__main__":
    main()
