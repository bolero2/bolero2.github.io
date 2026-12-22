"""Build the static GitHub Pages tree. Run with uv run build.py."""

# /// script
# requires-python = ">=3.10"
# dependencies = ["pygments==2.19.2","markdown==3.10.2","beautifulsoup4==4.14.3"]
# ///
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from email.utils import format_datetime
from html import escape as esc
from pathlib import Path
from urllib.parse import urlencode

import markdown
from syntax import highlight_blocks
from bs4 import BeautifulSoup

base = "https://kslej.github.io"
settings = json.loads(Path("content/settings.json").read_text())
brand = esc(settings["title"])
repo = "https://github.com/kslej/kslej.github.io"


out = Path("preview" if "--preview" in sys.argv else "docs")
if out.exists():
    if not (out / ".nojekyll").exists():
        raise RuntimeError("Unexpected destination")
    shutil.rmtree(out)
out.mkdir()
(out / ".nojekyll").touch()
for name in [
    "mark.svg",
    "terrain.svg",
    "style.css",
    "search.js",
    "math.js",
    "article.js",
]:
    shutil.copy("site/" + name, out / name)
shutil.copytree("site/katex", out / "katex")
shutil.copytree("site/editor", out / "editor")
shutil.copytree("site/diagrams", out / "diagrams")
(out / "media").mkdir()
posts = []
for folder in ["articles", "posts"] + (["drafts"] if out.name == "preview" else []):
    for file in sorted(Path("content", folder).glob("*")):
        if file.suffix not in [".html", ".md"]:
            continue
        raw = file.read_text().lstrip()
        if raw.startswith("+++"):
            header, body = raw[3:].split("+++", 1)
            p = json.loads(header)
        else:
            p, offset = json.JSONDecoder().raw_decode(raw)
            body = raw[offset:].removeprefix("\n")
        if not isinstance(p.get("title"), str) or not p["title"].strip():
            raise ValueError(file)
        if p.get("series"):
            if type(p.get("order")) is not int or p["order"] < 1:
                raise ValueError(f"{file}: 시리즈 순서는 1 이상의 정수여야 합니다")
        p["slug"] = file.stem
        p["file"] = file.as_posix()
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", file.stem):
            raise ValueError(file)
        p.setdefault("topic", "기타")
        if not re.fullmatch(r"[^/<>]+", p["topic"]):
            raise ValueError(p["topic"])
        if file.suffix == ".md":
            body = markdown.markdown(
                body, extensions=["tables", "fenced_code", "sane_lists"]
            )
        s = BeautifulSoup(body, "html.parser")
        for bad in s.select("script,iframe,form,style,object"):
            bad.decompose()
        for tag in s.find_all():
            for attr in list(tag.attrs):
                if attr.startswith("on") or attr == "style":
                    del tag[attr]
            if tag.get("href", "").lower().startswith("javascript:"):
                del tag["href"]
        for img in s.select("img,video"):
            src = img["src"]
            if not re.fullmatch(r"/media/[a-zA-Z0-9_.-]+", src):
                raise ValueError(src[:50])
            shutil.copy("content" + src, out / src[1:])
            img["loading"] = "lazy"
            if img.name == "img" and not img.get("alt"):
                img["alt"] = p["title"] + " 그림"
        for i, h in enumerate(s.select("h2,h3,h4")):
            h["id"] = "part-" + str(i)
        p.setdefault("path", "/posts/" + file.stem + "/")
        if not re.fullmatch(r"/(?:[a-zA-Z0-9_-]+/)+", p["path"]):
            raise ValueError(p["path"])
        p["summary"] = next(
            (
                x.get_text(" ", strip=True)[:145]
                for x in s.select("p")
                if len(x.text) > 22
            ),
            p["title"],
        )
        headings = s.select("h2,h3")
        p["toc"] = ""
        if len(headings) >= 3:
            links = "".join(
                f'<li><a href="#{h["id"]}">{esc(h.get_text(" ", strip=True))}</a></li>'
                for h in headings
            )
            p["toc"] = (
                "<details><summary>이 글의 목차</summary><ul>"
                + links
                + "</ul></details>"
            )
        p["search"] = " ".join(s.get_text(" ", strip=True).lower().split())
        highlight_blocks(s, file.stem)
        p["body"] = str(s)
        posts.append(p)
posts.sort(key=lambda p: (p["date"], p.get("order", 0)), reverse=True)


article_paths = {p["path"] for p in posts}


def live_links(body):
    """Keep link labels when a referenced post is retired."""
    page = BeautifulSoup(body, "html.parser")
    for link in page.select("a[href]"):
        # Keep the imported article text intact when GitHub handles change.
        if link["href"].startswith("https://github.com/bolero2/"):
            link["href"] = link["href"].replace("github.com/bolero2/", "github.com/kslej/", 1)
        path = link["href"].split("#")[0].split("?")[0]
        if (
            path.startswith(("/posts/", "/blog/"))
            and path not in article_paths
            and path != "/blog/"
        ):
            link.unwrap()
    return str(page)


for post in posts:
    post["body"] = live_links(post["body"])


def write(path, body):
    f = out / path.lstrip("/")
    if path.endswith("/"):
        f = f / "index.html"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(body)


def layout(path, title, description, content, post=None):
    meta = ""
    if post:
        data = {
            "@context": "https://schema.org",
            "@type": "BlogPosting",
            "headline": title,
            "author": {
                "@type": "Person",
                "name": "Dae-Cheol Noh",
                "url": base + "/about/",
            },
            "datePublished": post["date"],
            "url": base + path,
            "description": description,
        }
        meta = (
            '<script type="application/ld+json">'
            + json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
            + "</script>"
        )
    if post:
        meta += '<script defer src="/article.js?v=2"></script>'
    if post and post["category"] in ("ML", "Papers") and "$" in post["body"]:
        meta += '<link rel="stylesheet" href="/katex/katex.min.css"><script defer src="/katex/katex.min.js"></script><script defer src="/katex/auto-render.min.js"></script><script defer src="/math.js"></script>'
    if path == "/admin/":
        meta += """<meta name="robots" content="noindex,nofollow"><meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'self'; connect-src 'self' https://api.github.com; img-src 'self' blob: data:; media-src 'self' blob:; style-src 'self'; base-uri 'none'; frame-src 'self'; form-action 'none'; object-src 'none'"><link rel="stylesheet" href="/editor/admin.css">"""
    title = brand if path == "/" else esc(title) + " · " + brand
    nav = "".join(
        f'<a href="{link}"'
        + (' aria-current="page"' if path == link else "")
        + ">"
        + label
        + "</a>"
        for link, label in [
            ("/", "글"),
            ("/projects/", "프로젝트"),
            ("/posts/blog-operations/", "블로그 운영법"),
            ("/about/", "소개"),
            ("/profile/", "프로필"),
        ]
        if not link.startswith("/posts/") or link in article_paths
    )
    write(
        path,
        f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><meta name="description" content="{esc(description)}"><link rel="canonical" href="{base + path}">
<meta property="og:type" content="{"article" if post else "website"}"><meta property="og:title" content="{title}"><meta property="og:url" content="{base + path}"><meta property="og:description" content="{esc(description)}">
<link rel="icon" href="/mark.svg"><link rel="alternate" type="application/rss+xml" title="{brand}" href="/feed.xml"><link rel="stylesheet" href="/style.css">{meta}</head>
<body><header><a class="logo" href="/"><img src="/mark.svg" alt="">{brand}</a><nav>{nav}<a class="gh" href="https://github.com/kslej">GitHub ↗</a></nav></header>
<main>{content}</main><footer><span>© Dae-Cheol Noh</span><a href="/admin/">로그인</a><a href="/feed.xml">RSS ↗</a><a href="#">맨 위로 ↑</a></footer></body></html>''',
    )


# One listing per subject, including links to every available edition.
by_slug = {p["slug"]: p for p in posts}
for post in posts:
    if not post.get("editions"):
        continue
    group = [by_slug[slug] for slug in post["editions"] if slug in by_slug] + [post]
    for j, p in enumerate(group):
        p["secondary"] = j > 0
        p["versions"] = [q for q in group if q is not p]
listing = [p for p in posts if not p.get("secondary")]
# One chapter per subject. A series may be set on an alternate edition.
chapters = {}
series_groups = {}
for primary in listing:
    versions = [primary, *primary.get("versions", [])]
    assigned = [q for q in versions if q.get("series")]
    if len(assigned) > 1:
        raise ValueError(f"{primary['slug']}: 시리즈는 한 판본에만 지정하세요")
    chapter = assigned[0] if assigned else None
    if chapter:
        series_groups.setdefault(chapter["series"], []).append(chapter)
        for version in versions:
            chapters[version["slug"]] = chapter
for group in series_groups.values():
    if len({q["order"] for q in group}) != len(group):
        raise ValueError(f"{group[0]['series']}: 중복된 시리즈 순서")
    group.sort(key=lambda q: q["order"])

categories = {"": "전체", **settings["categories"]}
for key, label in categories.items():
    if key and not re.fullmatch("[A-Za-z0-9_-]+", key):
        raise ValueError(key)
    categories[key] = esc(label)
write(
    "search.json",
    json.dumps(
        {
            p["path"]: " ".join(
                q.get("search", "") for q in [p] + p.get("versions", [])
            )
            for p in listing
        },
        ensure_ascii=False,
    ),
)
buttons = rows = ""
for c, label in categories.items():
    count = sum(not c or p["category"] == c for p in listing)
    if count:
        buttons += f'<button value="{c}">{label}<sup>{count}</sup></button>'
for p in listing:
    c = p["category"]
    middle = esc(p["topic"])
    chapter = chapters.get(p["slug"])
    name, number, badge = "", "", ""
    if chapter:
        name = esc(chapter["series"])
        number = series_groups[chapter["series"]].index(chapter) + 1
        badge = f'<span class="series-label">{name} · {number}편</span>'
    rows += f'''<a class="row" data-category="{c}" data-middle="{middle}" data-series="{name}" data-number="{number}" href="{p["path"]}"><div><small>{categories[c]} &nbsp;›&nbsp; {middle}</small>{badge}<b>{esc(p["title"])}</b></div><time datetime="{p["date"]}">{p["date"].replace("-", ".")}</time><i>↗</i></a>'''
heading = esc(settings["heading"].strip())
hero_title = f"<h1>{heading}<span>.</span></h1>" if heading else ""
layout(
    "/",
    settings["title"],
    settings["description"],
    f"""
<section class="hero"><div>{hero_title}<p>{esc(settings["intro"]).replace(chr(10), "<br>")}</p></div><img alt="" src="/terrain.svg"></section>
<div class="bar"><div class="filters" aria-label="대분류">{buttons}</div><label class="search"><svg width="18" height="18" viewBox="0 0 20 20" stroke="currentColor" fill="none" stroke-width="1.6"><circle cx="8" cy="8" r="6"/><path d="M12 12l6 6"/></svg><input type="search" aria-label="글 검색" placeholder="제목 · 본문 검색"></label></div>
<div class="topic-strip" hidden>
<button id="prev-topic" aria-label="중분류 왼쪽으로 이동" aria-controls="middle" hidden>‹</button>
<div id="middle" role="group" aria-label="중분류"></div>
<button id="next-topic" aria-label="중분류 오른쪽으로 이동" aria-controls="middle" hidden>›</button>
</div>
<div class="sub"><select id="series-filter" aria-label="시리즈"></select><select id="sort" aria-label="글 정렬">
<option value="date-desc">날짜 내림차순</option>
<option value="date-asc">날짜 오름차순</option>
<option value="title-asc">제목 오름차순</option>
<option value="title-desc">제목 내림차순</option>
</select><button id="reset">초기화</button><output aria-live="polite"></output></div>
{rows}<p id="empty" role="status" hidden>검색 결과가 없습니다. 다른 단어나 분류로 찾아보세요.</p><script src="/search.js?v=2"></script>""",
)
for p in posts:
    c = p["category"]
    source = " · 환경 정보 익명화" if p.get("anonymized") else ""
    for q in p.get("versions", []):
        source += (
            f''' · <a href="{q["path"]}">{esc(q.get("editionLabel", q.get("source", "다른")))} 버전</a>'''
        )
    series = bottom = ""
    chapter = chapters.get(p["slug"])
    if chapter:
        name = chapter["series"]
        group = series_groups[name]
        idx = group.index(chapter)
        series_url = esc(urlencode({"series": name}))
        links = []
        for i, q in enumerate(group):
            active = ' aria-current="page"' if i == idx else ""
            href = p["path"] if i == idx else q["path"]
            title = p["title"] if i == idx else q["title"]
            links.append(
                f'<li><a href="{href}"{active}><span>{i + 1:02}</span>{esc(title)}</a></li>'
            )
        series = (
            '<aside class="series-card" aria-label="시리즈 목차"><details open>'
            f'<summary><span>시리즈　{idx + 1} / {len(group)}</span>{esc(name)}</summary>'
            f'<ol>{"".join(links)}</ol>'
            f'<a class="series-all" href="/?{series_url}">시리즈 전체 보기 →</a>'
            '</details></aside>'
        )
        bottom = (
            '<div class="series">'
            + "".join(
                f'<a href="{group[j]["path"]}">{label} {esc(group[j]["title"])}</a>'
                for j, label in [(idx - 1, "← 이전 글"), (idx + 1, "다음 글 →")]
                if 0 <= j < len(group)
            )
            + "</div>"
        )
    category_url = esc(urlencode({"category": c, "middle": p["topic"]}))
    layout(
        p["path"],
        p["title"],
        p["summary"],
        f"""<div class="{'series-layout' if series else 'single-layout'}">{series}<article><a class="k" href="/?{category_url}">← {categories[c]} › {esc(p["topic"])}</a><h1>{esc(p["title"])}</h1><div class="meta"><time>{p["date"]}</time>{source}</div>{p["toc"]}<div class="prose">{p["body"]}</div><hr>{bottom}<div class="actions"><a href="/">← 전체 글</a></div></article></div>""",
        p,
    )
for page, title in [
    ("projects", "프로젝트"),
    ("about", "소개"),
    ("profile", "노대철 · Dae-Cheol Noh"),
]:
    raw_body = Path("content/" + page + ".md").read_text()
    for src in re.findall(r"/media/([A-Za-z0-9_-]+[.](?:jpg|png|gif|webp))", raw_body):
        shutil.copy(Path("content/media") / src, out / "media" / src)
    body = live_links(
        markdown.markdown(raw_body, extensions=["tables", "fenced_code", "sane_lists"])
    )
    layout(
        "/" + page + "/",
        title,
        BeautifulSoup(body, "html.parser").get_text(" ")[:130],
        f'<article><div class="k">{brand} / {page}</div><h1>{title}</h1>{body}</article>',
    )
# Only public source files reach the editor. No local draft is exported.
published = [p["file"] for p in posts if not p["file"].startswith("content/drafts/")]
published += [
    "content/" + f for f in ("about.md", "projects.md", "profile.md", "settings.json")
]
write(
    "editor/content.json",
    json.dumps(
        {name: Path(name).read_text() for name in published}, ensure_ascii=False
    ),
)
layout("/admin/", "블로그 관리", "글과 설정 편집", Path("site/admin.html").read_text())
for old, target in [("/blog/", "/"), ("/resume/", "/profile/")]:
    write(
        old,
        f'<!doctype html><html lang="ko"><meta charset="utf-8"><title>{brand}</title><meta http-equiv="refresh" content="0;url={target}"><link rel="canonical" href="{base + target}"><a href="{target}">이동하기</a></html>',
    )
layout(
    "/404.html",
    "404",
    "페이지를 찾을 수 없습니다.",
    '<article><h1>페이지를 찾을 수 없습니다.</h1><a href="/">전체 글에서 검색하기</a></article>',
)
paths = ["/", "/about/", "/projects/", "/profile/"] + [p["path"] for p in posts]
assert len(set(paths)) == len(paths)
write(
    "sitemap.xml",
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
    + "".join(f"<url><loc>{base + x}</loc></url>" for x in paths)
    + "</urlset>",
)
write("robots.txt", f"User-agent: *\nAllow: /\nSitemap: {base}/sitemap.xml\n")
items = ""
for p in posts:
    date = format_datetime(
        datetime.fromisoformat(p["date"]).replace(tzinfo=timezone.utc)
    )
    items += f"""<item><title>{esc(p["title"])}</title><link>{base + p["path"]}</link><guid>{base + p["path"]}</guid><pubDate>{date}</pubDate><description>{esc(p["summary"])}</description></item>"""
write(
    "feed.xml",
    f'<rss version="2.0"><channel><title>{brand}</title><link>{base}/</link><description>{esc(settings["description"])}</description>{items}</channel></rss>',
)
print(len(posts), "posts in", out)
