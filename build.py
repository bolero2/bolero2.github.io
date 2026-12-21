"""Build the static GitHub Pages tree. Run with uv run build.py."""
# /// script
# requires-python = ">=3.10"
# dependencies = ["markdown==3.10.2","beautifulsoup4==4.14.3"]
# ///
import json, re, shutil, sys
from pathlib import Path
from html import escape as esc
from datetime import datetime, timezone
from email.utils import format_datetime
import markdown
from bs4 import BeautifulSoup

base='https://bolero2.github.io'
out=Path('preview' if '--preview' in sys.argv else 'docs')
if out.exists():
    if not (out/'.nojekyll').exists():raise RuntimeError('Unexpected destination')
    shutil.rmtree(out)
out.mkdir()
(out/'.nojekyll').touch()
for name in ['mark.svg','terrain.svg','style.css','search.js','math.js']:
    shutil.copy('site/'+name,out/name)
shutil.copytree('site/katex',out/'katex')
(out/'media').mkdir()
posts=[]
for folder in ['articles','posts']+(['drafts'] if out.name=='preview' else []):
    for file in sorted(Path('content',folder).glob('*')):
        if file.suffix not in ['.html','.md']:continue
        header,body=file.read_text().split('\n',1)
        p=json.loads(header)
        if file.suffix=='.md':
            body=markdown.markdown(body,extensions=['tables','fenced_code','sane_lists'])
        s=BeautifulSoup(body,'html.parser')
        for bad in s.select('script,iframe,form,style,object'):bad.decompose()
        for tag in s.find_all():
            for attr in list(tag.attrs):
                if attr.startswith('on') or attr=='style':del tag[attr]
            if tag.get('href','').lower().startswith('javascript:'):del tag['href']
        for img in s.select('img'):
            src=img['src']
            if not re.fullmatch(r'/media/[a-zA-Z0-9_.-]+',src):raise ValueError(src[:50])
            shutil.copy('content'+src,out/src[1:])
            img['loading']='lazy'
            if not img.get('alt'):img['alt']=p['title']+' 그림'
        for i,h in enumerate(s.select('h2,h3,h4')):h['id']='part-'+str(i)
        p.setdefault('path','/posts/'+file.stem+'/')
        p['summary']=next((x.get_text(' ',strip=True)[:145] for x in s.select('p') if len(x.text)>22),p['title'])
        p['body']=str(s)
        posts.append(p)
posts.sort(key=lambda p:(p['date'],p.get('order',0)),reverse=True)
def write(path,body):
    f=out/path.lstrip('/')
    if path.endswith('/'):f=f/'index.html'
    f.parent.mkdir(parents=True,exist_ok=True)
    f.write_text(body)

def layout(path,title,description,content,post=None):
    meta=''
    if post:
        data={'@context':'https://schema.org','@type':'BlogPosting','headline':title,'author':{'@type':'Person','name':'Dae-Cheol Noh','url':base+'/about/'},'datePublished':post['date'],'url':base+path,'description':description}
        meta='<script type="application/ld+json">'+json.dumps(data,ensure_ascii=False).replace('<','\\u003c')+'</script>'
    if post and post['category'] in ('ML','Papers') and '$' in post['body']:
        meta+='<link rel="stylesheet" href="/katex/katex.min.css"><script defer src="/katex/katex.min.js"></script><script defer src="/katex/auto-render.min.js"></script><script defer src="/math.js"></script>'
    title=esc(title)+' · bolero2'
    nav=''.join(f'<a href="{link}"'+(' aria-current="page"' if path==link else '')+'>'+label+'</a>' for link,label in [('/','글'),('/projects/','프로젝트'),('/about/','소개')])
    write(path,f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><meta name="description" content="{esc(description)}"><link rel="canonical" href="{base+path}">
<meta property="og:type" content="{'article' if post else 'website'}"><meta property="og:title" content="{title}"><meta property="og:url" content="{base+path}"><meta property="og:description" content="{esc(description)}">
<link rel="icon" href="/mark.svg"><link rel="alternate" type="application/rss+xml" title="bolero2" href="/feed.xml"><link rel="stylesheet" href="/style.css">{meta}</head>
<body><header><a class="logo" href="/"><img src="/mark.svg" alt="">bolero2</a><nav>{nav}<a href="https://github.com/bolero2">GitHub ↗</a></nav></header>
<main>{content}</main><footer><span>© Dae-Cheol Noh</span><a href="/feed.xml">RSS ↗</a><a href="#">맨 위로 ↑</a></footer></body></html>''')

# One listing per subject, including links to every available edition.
notion=json.loads(Path('content/notion.json').read_text())
items_by_path={p['path']:p for p in posts}
for n in notion:
    path='/posts/notion-'+n['url'][-32:-22]+'/'
    if path not in items_by_path:
        items_by_path[path]=dict(n,path=n['url'],source='Notion',external=True)
groups={0:'Semantic-Segmentation',1:'Principle-of-NMS',12:'kl-divergence',20:'regression-statistics',23:'detr',24:'vit-baselines',26:'bit-sparsity',27:'ocr-segmentation',29:'HttpURLConnection',30:'cuda-cudnn',34:'apt-repair',36:'install-anaconda',40:'selenium'}
for i,slug in groups.items():
    n=notion[i]
    candidates=[p for p in posts if slug in p['path']]
    if slug=='detr': candidates += [p for p in posts if 'DETR-' in p['path']]
    if slug=='vit-baselines': candidates += [p for p in posts if 'ViT-baselines' in p['path']]
    candidates.append(items_by_path['/posts/notion-'+n['url'][-32:-22]+'/'])
    for j,p in enumerate(candidates):
        p['secondary']=j>0
        p['versions']=[q for q in candidates if q!=p and not q.get('external')]
listing=sorted([p for p in items_by_path.values() if not p.get('secondary')],key=lambda p:(p['date'],p.get('order',0)),reverse=True)
categories={'':'전체','ML':'ML','Papers':'논문 리뷰','Systems':'인프라','Dev':'개발','Agents':'Agents'}
buttons=rows=''
for c,label in categories.items():
    count=sum(not c or p['category']==c for p in listing)
    if count:buttons+=f'<button value="{c}">{label}<sup>{count}</sup></button>'
for p in listing:
    c=p['category']
    tags=esc(' '.join(p.get(k,'') for k in ('series','summary','source','category')))
    rows+=f'''<a class="row" data-category="{c}" data-tags="{tags}" href="{p['path']}"><time>{p['date'].replace('-','.')}</time><small>{categories[c]}</small><b>{esc(p['title'])}{' <small>Notion ↗</small>' if p.get('external') else ''}</b><i>↗</i></a>'''
layout('/','노대철의 개발 블로그','노대철(Dae-Cheol Noh)의 머신러닝, 컴퓨터 비전, 인프라 및 AI Agent 개발 기록',f'''
<section class="hero"><div><div class="k">DAE-CHEOL NOH &nbsp; / &nbsp; 노대철</div><h1>Notes<span>.</span></h1><p>논문을 읽고, 코드를 짜고, 직접 돌려보며<br>궁금했던 것들을 기록합니다.</p></div><img alt="" src="/terrain.svg"></section>
<div class="bar"><div class="filters">{buttons}</div><label class="search"><svg width="18" height="18" viewBox="0 0 20 20" stroke="currentColor" fill="none" stroke-width="1.6"><circle cx="8" cy="8" r="6"/><path d="M12 12l6 6"/></svg><input type="search" aria-label="글 검색" placeholder="글 검색"></label></div>
{rows}<p id="empty" role="status" hidden>검색 결과가 없습니다. 다른 단어나 분류로 찾아보세요.</p><script src="/search.js"></script>''')
for p in posts:
    c=p['category']
    source=f''' · <a href="{esc(p['url'])}">{p['source']} 원문 ↗</a>''' if p.get('url') else ''
    for q in p.get('versions',[]):
        source+=f''' · <a href="{q['path']}">{q['source']} 판</a>'''
    series=bottom=''
    if 'series' in p:
        group=sorted([q for q in posts if p['series']==q.get('series')],key=lambda q:q['order'])
        idx=group.index(p)
        series=f'<details><summary>{p["series"]} · {idx+1} / {len(group)}</summary><ol>'+''.join(f'<li><a href="{q["path"]}">{esc(q["title"])}</a></li>' for q in group)+'</ol></details>'
        bottom='<div class="series">'+''.join(f'<a href="{group[j]["path"]}">{label} {esc(group[j]["title"])}</a>' for j,label in [(idx-1,'← 이전 글'),(idx+1,'다음 글 →')] if 0<=j<len(group))+'</div>'
    layout(p['path'],p['title'],p['summary'],f'''<article><a class="k" href="/?category={c}">← {categories[c]}</a><h1>{esc(p['title'])}</h1><div class="meta"><time>{p['date']}</time> · 노대철{source}</div>{series}<div class="prose">{p['body']}</div><hr>{bottom}<a href="/">← 전체 글</a></article>''',p)
for page,title in [('projects','프로젝트'),('about','노대철 · Dae-Cheol Noh')]:
    body=markdown.markdown(Path('content/'+page+'.md').read_text())
    layout('/'+page+'/',title,BeautifulSoup(body,'html.parser').get_text(' ')[:130],f'<article><div class="k">bolero2 / {page}</div><h1>{title}</h1>{body}</article>')
for old,target in [('/blog/','/'),('/resume/','/about/')]:
    write(old,f'<!doctype html><html lang="ko"><meta charset="utf-8"><title>bolero2</title><meta http-equiv="refresh" content="0;url={target}"><link rel="canonical" href="{base+target}"><a href="{target}">이동하기</a></html>')
layout('/404.html','404','페이지를 찾을 수 없습니다.','<article><h1>페이지를 찾을 수 없습니다.</h1><a href="/">전체 글에서 검색하기</a></article>')
paths=['/','/about/','/projects/']+[p['path'] for p in posts]
assert len(set(paths))==len(paths)
write('sitemap.xml','<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'+''.join(f'<url><loc>{base+x}</loc></url>' for x in paths)+'</urlset>')
write('robots.txt',f'User-agent: *\nAllow: /\nSitemap: {base}/sitemap.xml\n')
items=''
for p in posts:
    date=format_datetime(datetime.fromisoformat(p['date']).replace(tzinfo=timezone.utc))
    items+=f'''<item><title>{esc(p['title'])}</title><link>{base+p['path']}</link><guid>{base+p['path']}</guid><pubDate>{date}</pubDate><description>{esc(p['summary'])}</description></item>'''
write('feed.xml',f'<rss version="2.0"><channel><title>bolero2</title><link>{base}/</link><description>노대철의 개발 기록</description>{items}</channel></rss>')
print(len(posts),'posts in',out)
