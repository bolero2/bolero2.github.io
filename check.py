"""Check generated articles, local references, and publication exclusions."""

# /// script
# dependencies = ["beautifulsoup4==4.14.3"]
# ///
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

root = Path("preview" if "--preview" in sys.argv else "docs")
errors = []
for f in [
    *root.rglob("*.html"),
    *Path("content/articles").glob("*"),
    *Path("content/posts").glob("*"),
]:
    text = f.read_text()
    if root in f.parents:
        page = BeautifulSoup(text, "html.parser")
        # Rejoin tokens so syntax markup cannot hide credentials from the scan.
        for span in page.select("pre[data-lang] span[class^='tok-']"):
            if set(span.attrs) == {"class"}:
                span.unwrap()
        text = str(page)
    if re.search(
        r"(?i)(?:\b[a-z0-9]{6}\.[a-z0-9]{16}\b|-----BEGIN [A-Z ]*PRIVATE KEY|github_pat_|ghp_\w{30}|AKIA[A-Z0-9]{16}|/Users/(?!{username})|file://(?!/var/(?:cuda|nv-tensorrt)-repo-)|\.atlassian\.net|X-Amz-Signature=|\b(?:10|192\.168)\.\d+\.\d+\.\d+:\d+)",
        text,
    ):
        errors.append((f, "review possible sensitive data"))
    if root not in f.parents:
        continue
    for caption in page.select(".prose figcaption"):
        if caption.get_text(strip=True).endswith("ALT"):
            errors.append((f, "review imported ALT control in caption"))
    for table in page.select(".prose table"):
        if table == table.find_previous_sibling():
            errors.append((f, "repeated adjacent table"))
    for card in page.select(".series-card"):
        links = [a["href"] for a in card.select("li a[href]")]
        active = card.select('li a[aria-current="page"]')
        current = "/" + f.parent.relative_to(root).as_posix() + "/"
        if len(links) != len(set(links)) or len(active) != 1 or active[0]["href"] != current:
            errors.append((f, "inconsistent series navigation"))
    # Allow the original public archive, AISTT demo and papers collection only.
    if f == root / "profile/index.html":
        archive = "https://www.notion.so/Posts-f1e00662053841fba67cc7e5f3402e66"
        text = text.replace(f'<a href="{archive}">{archive}</a>', "", 1)
        for page_id in ("0c081891cb8b4cfab63b7def2616ebdc", "85d2d763189f4de3acc5e378ea4f1c71"):
            text = text.replace(f'<a href="https://www.notion.so/{page_id}">', "", 1)
    if "notion.site/" in text or "notion.so/" in text:
        errors.append((f, "external Notion link"))
    for t in page.select("a[href],img,video,link,script[src]"):
        url = t.get("src", t.get("href", ""))
        if t.name == "img" and not url.startswith("/"):
            errors.append((f, "nonlocal image"))
        if url.startswith("/"):
            local = root / unquote(urlsplit(url).path[1:])
            if local.is_dir():
                local = local / "index.html"
            if not local.is_file():
                errors.append((f, "missing local file"))
    for script in page.select('script[type="application/ld+json"]'):
        json.loads(script.string)
for xml in root.glob("*.xml"):
    ET.parse(xml)
for f in Path("content/articles").glob("2022-*.html"):
    assert list((root / "blog").glob("*/" + f.stem + "/index.html"))
for f in Path("content/drafts").glob("*.md"):
    if root.name == "docs":
        assert not (root / "posts" / f.stem).exists()
print(len(list(root.rglob("*.html"))), "HTML pages checked")
if errors:
    sys.exit(str(errors))
