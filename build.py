"""Build the static GitHub Pages tree. Run with uv run build.py."""

# /// script
# requires-python = ">=3.10"
# dependencies = ["markdown==3.10.2","beautifulsoup4==4.14.3"]
# ///
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from email.utils import format_datetime
from html import escape as esc
from pathlib import Path

import markdown
from bs4 import BeautifulSoup

base = "https://bolero2.github.io"
settings = json.loads(Path("content/settings.json").read_text())
repo = "https://github.com/bolero2/bolero2.github.io"


def edit(file, label="수정", action="edit"):
    return f'<a class="edit" href="{repo}/{action}/master/{file}">{label} ↗</a>'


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
    "admin.js",
]:
    shutil.copy("site/" + name, out / name)
shutil.copytree("site/katex", out / "katex")
(out / "media").mkdir()
posts = []
for folder in ["articles", "posts"] + (["drafts"] if out.name == "preview" else []):
    for file in sorted(Path("content", folder).glob("*")):
        if file.suffix not in [".html", ".md"]:
            continue
        header, body = file.read_text().split("\n", 1)
        p = json.loads(header)
        p["slug"] = file.stem
        p["file"] = file.as_posix()
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", file.stem):
            raise ValueError(file)
        p.setdefault("topic", "기타/기록")
        if not re.fullmatch(r"[^/<>]+/[^/<>]+", p["topic"]):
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
        p["body"] = str(s)
        posts.append(p)
posts.sort(key=lambda p: (p["date"], p.get("order", 0)), reverse=True)


article_paths = {p["path"] for p in posts}


def live_links(body):
    """Keep link labels when a referenced post is retired."""
    page = BeautifulSoup(body, "html.parser")
    for link in page.select("a[href]"):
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
        meta += '<script defer src="/article.js"></script>'
    if post and post["category"] in ("ML", "Papers") and "$" in post["body"]:
        meta += '<link rel="stylesheet" href="/katex/katex.min.css"><script defer src="/katex/katex.min.js"></script><script defer src="/katex/auto-render.min.js"></script><script defer src="/math.js"></script>'
    if path == "/admin/":
        meta += '<meta name="robots" content="noindex,nofollow">'
    title = esc(title) + " · bolero2"
    nav = "".join(
        f'<a href="{link}"'
        + (' aria-current="page"' if path == link else "")
        + ">"
        + label
        + "</a>"
        for link, label in [
            ("/", "글"),
            ("/projects/", "프로젝트"),
            ("/about/", "소개"),
            ("/profile/", "프로필"),
        ]
    )
    write(
        path,
        f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><meta name="description" content="{esc(description)}"><link rel="canonical" href="{base + path}">
<meta property="og:type" content="{"article" if post else "website"}"><meta property="og:title" content="{title}"><meta property="og:url" content="{base + path}"><meta property="og:description" content="{esc(description)}">
<link rel="icon" href="/mark.svg"><link rel="alternate" type="application/rss+xml" title="bolero2" href="/feed.xml"><link rel="stylesheet" href="/style.css">{meta}</head>
<body><header><a class="logo" href="/"><img src="/mark.svg" alt="">bolero2</a><nav>{nav}<a class="gh" href="https://github.com/bolero2">GitHub ↗</a></nav></header>
<main>{content}</main><footer><span>© Dae-Cheol Noh</span><a href="/admin/">관리</a><a href="/feed.xml">RSS ↗</a><a href="#">맨 위로 ↑</a></footer></body></html>''',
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
categories = {
    "": "전체",
    "ML": "AI · 연구",
    "Systems": "인프라",
    "Dev": "소프트웨어",
    "Agents": "AI 에이전트",
}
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
    middle, leaf = map(esc, p["topic"].split("/"))
    rows += f'''<a class="row" data-category="{c}" data-middle="{middle}" data-leaf="{leaf}" data-tags="{esc(p.get("series", ""))}" href="{p["path"]}"><div><small>{categories[c]} &nbsp;›&nbsp; {middle} &nbsp;›&nbsp; {leaf}</small><b>{esc(p["title"])}</b></div><time>{p["date"].replace("-", ".")}</time><i>↗</i></a>'''
layout(
    "/",
    settings["title"],
    settings["description"],
    f"""
<section class="hero"><div><h1>{esc(settings["heading"])}<span>.</span></h1><p>{esc(settings["intro"]).replace(chr(10), "<br>")}</p></div><img alt="" src="/terrain.svg"></section>
<div class="bar"><div class="filters" aria-label="대분류">{buttons}</div><label class="search"><svg width="18" height="18" viewBox="0 0 20 20" stroke="currentColor" fill="none" stroke-width="1.6"><circle cx="8" cy="8" r="6"/><path d="M12 12l6 6"/></svg><input type="search" aria-label="글 검색" placeholder="제목 · 본문 검색"></label></div>
<div class="sub"><select id="middle" aria-label="중분류"></select><select id="leaf" aria-label="소분류"></select><button id="reset">초기화</button><output aria-live="polite"></output></div>
{rows}<p id="empty" role="status" hidden>검색 결과가 없습니다. 다른 단어나 분류로 찾아보세요.</p><script src="/search.js"></script>""",
)
for p in posts:
    c = p["category"]
    source = ""
    for q in p.get("versions", []):
        source += (
            f''' · <a href="{q["path"]}">{esc(q.get("source", "다른"))} 버전</a>'''
        )
    series = bottom = ""
    if "series" in p:
        group = sorted(
            [q for q in posts if p["series"] == q.get("series")],
            key=lambda q: q["order"],
        )
        idx = group.index(p)
        series = (
            f"<details><summary>{p['series']} · {idx + 1} / {len(group)}</summary><ol>"
            + "".join(
                f'<li><a href="{q["path"]}">{esc(q["title"])}</a></li>' for q in group
            )
            + "</ol></details>"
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
    layout(
        p["path"],
        p["title"],
        p["summary"],
        f"""<article><a class="k" href="/?category={c}">← {categories[c]} · {esc(p["topic"].replace("/", " › "))}</a><h1>{esc(p["title"])}</h1><div class="meta"><time>{p["date"]}</time> · 노대철{source}</div>{series}{p["toc"]}<div class="prose">{p["body"]}</div><hr>{bottom}<div class="actions"><a href="/">← 전체 글</a>{edit(p["file"], "이 글 수정")}</div></article>""",
        p,
    )
for page, title in [
    ("projects", "프로젝트"),
    ("about", "소개"),
    ("profile", "노대철 · Dae-Cheol Noh"),
]:
    body = live_links(markdown.markdown(Path("content/" + page + ".md").read_text()))
    layout(
        "/" + page + "/",
        title,
        BeautifulSoup(body, "html.parser").get_text(" ")[:130],
        f'<article><div class="k">bolero2 / {page}</div><h1>{title}</h1>{body}<hr>{edit("content/" + page + ".md", "페이지 수정")}</article>',
    )
tools = "".join(
    edit("content/" + name, label)
    for name, label in [
        ("settings.json", "홈 문구"),
        ("about.md", "소개"),
        ("profile.md", "프로필"),
        ("projects.md", "프로젝트"),
    ]
)
manage = "".join(
    f'''<div class="entry"><a href="{p["path"]}">{esc(p["title"])} <small>{esc(p.get("source", ""))}</small></a>{edit(p["file"])}{edit(p["file"], "삭제", "delete")}</div>'''
    for p in posts
)
layout(
    "/admin/",
    "블로그 관리",
    "글과 설정 편집",
    f'''<article class="admin"><h1>블로그 관리</h1><p>저장소에 쓰기 권한이 있는 GitHub 계정으로 로그인하세요. 편집기에서 <b>Commit changes</b>로 master에 저장하면 자동으로 배포됩니다. <a href="{repo}/actions">배포 기록 ↗</a></p>
<div class="tools">{tools}<a href="{repo}/upload/master/content/media">이미지 업로드 ↗</a></div>
<h2>새 글</h2><form><label>제목<input required name="title" placeholder="글 제목"></label><label>주소<input name="slug" required pattern="[a-z0-9-]+" placeholder="my-new-post"></label>
<label>대분류<select name="category">{"".join(f'<option value="{k}">{v}</option>' for k, v in categories.items() if k)}</select></label>
<label>중분류<input name="middle" required pattern="[^/]+" placeholder="신경망"></label><label>소분류<input name="leaf" required pattern="[^/]+" placeholder="CNN"></label>
<button>GitHub에서 본문 작성 ↗</button></form>
<p>파일 첫 줄은 글 정보입니다. 그 아래에 Markdown으로 작성하세요. 그림은 <code>![설명](/media/example.png)</code>처럼 삽입합니다.</p>
<h2>글 관리</h2><input type="search" aria-label="글 찾기" placeholder="제목으로 찾기">{manage}</article><script src="/admin.js"></script>''',
)
for old, target in [("/blog/", "/"), ("/resume/", "/profile/")]:
    write(
        old,
        f'<!doctype html><html lang="ko"><meta charset="utf-8"><title>bolero2</title><meta http-equiv="refresh" content="0;url={target}"><link rel="canonical" href="{base + target}"><a href="{target}">이동하기</a></html>',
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
    f'<rss version="2.0"><channel><title>bolero2</title><link>{base}/</link><description>노대철의 개발 기록</description>{items}</channel></rss>',
)
print(len(posts), "posts in", out)
