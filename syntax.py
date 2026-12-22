"""Render fenced code and infer languages for unlabelled imported snippets."""

import re
from html import escape
from bs4 import BeautifulSoup
from pygments.lexers import get_lexer_by_name
from pygments.token import Token
from pygments.util import ClassNotFound


def language(block, source, slug):
    for element in (block, block.code):
        if element:
            for cls in element.get("class", []):
                if cls.startswith("language-"):
                    return cls[9:]
    start = source.lstrip()
    if start.startswith(">>>"):
        return "pycon"
    if re.match(r"^(?:\(base\) |\$ |\w+@\S+[:$])", start):
        return "console"
    if re.match(
        r"^(?:#!.*sh|sudo |ffmpeg |bash |git |curl |export |apt |pip |kubectl |wget )",
        start,
    ):
        return "bash"
    if slug == "android-http":
        if start.startswith("<"):
            return "xml"
        if start.startswith("["):
            return "json"
        return "http" if start.startswith("-----") else "java"
    if slug == "vim":
        return "vim"
    if slug in {"cuda-install", "cuda-cudnn", "kubeflow-gpu", "ffmpeg", "deb-packages"}:
        return "bash"
    if slug == "tensorrt" and not re.search(r"\b(import|torch|np)\b", start):
        return "text"
    if (
        slug.startswith(("gan-", "dl-", "regression", "selenium", "notion-"))
        or slug in {"k-means", "python-import", "apple-silicon", "retry"}
        or re.search(r"(?m)^(?:import |from \w+ import |def )", source)
    ):
        return "python"
    return "text"


def highlight_blocks(doc, slug):
    for block in doc.select("pre"):
        for br in block.select("br"):
            br.replace_with("\n")
        source = block.get_text()
        lang = language(block, source, slug)
        if lang in ("text", "plaintext", "none", "mermaid") or not source.strip():
            continue
        try:
            lexer = get_lexer_by_name(lang)
        except ClassNotFound:
            continue
        parts = []
        for _, token, value in lexer.get_tokens_unprocessed(source):
            val = escape(value, quote=False)
            if (
                token in Token.Name
                and token not in Token.Name.Builtin
                and token not in Token.Name.Function
                and token not in Token.Name.Class
                and token not in Token.Name.Tag
                and token not in Token.Name.Decorator
            ):
                parts.append(val)
            elif token in Token.Text or token in Token.Punctuation:
                parts.append(val)
            else:
                parts.append(
                    f'<span class="tok-{str(token).split(".")[1]}">{val}</span>'
                )
        html = "".join(parts)
        code = BeautifulSoup("<pre><code>" + html + "</code></pre>", "html.parser").code
        if code.get_text() == source:
            block.clear()
            block.append(code)
            block["data-lang"] = lang
