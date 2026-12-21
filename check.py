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
