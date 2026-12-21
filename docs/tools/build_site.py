#!/usr/bin/env python3
"""Render the project documentation with Pandoc 3.x.

Usage
-----
    python docs/tools/build_site.py

Workflow
--------
Read docs/site-config.json and the site stylesheet. Convert each listed
Markdown source, rewrite its links and write the corresponding HTML in
docs. Keep generated pages together with their source changes.
"""
from pathlib import Path
import html
import hashlib
import json
import posixpath
import re
import subprocess
from urllib.parse import urlsplit, quote

DOCS = Path(__file__).resolve().parents[1]
CONFIG = json.loads((DOCS / 'site-config.json').read_text(encoding='utf-8'))
NAV = CONFIG['nav']
PAGES = set(CONFIG['pages'])
REPO = CONFIG['repository']
E = html.escape
STYLE_BYTES = (DOCS / 'site.css').read_bytes()
STYLE_FILE = f'site-{hashlib.sha256(STYLE_BYTES).hexdigest()[:12]}.css'

def url_for(url, attribute):
    """Resolve a documentation link relative to the generated site or source
    repository.

    Parameters
    ----------
    url : str
        Link or asset address emitted by Pandoc.
    attribute : str
        HTML attribute holding the address, such as href or src.

    Returns
    -------
    str
        Rewritten page or resource link with query and fragment preserved.
    """
    part = urlsplit(html.unescape(url))
    if part.scheme or part.netloc or not part.path:
        return url
    path = posixpath.normpath(part.path)
    fragment = '#' + part.fragment if part.fragment else ''
    query = '?' + part.query if part.query else ''
    if path.endswith('.md') and path[:-3] in PAGES:
        return path[:-3]+'.html'+query+fragment
    if path.startswith('../'):
        target=path[3:]
        if attribute == 'src':
            target_url=REPO.replace('github.com','raw.githubusercontent.com')+'/main/'+quote(target)
        else:
            directory = (DOCS.parent / target).is_dir() or part.path.endswith('/')
            target_url=REPO+('/tree/main/' if directory else '/blob/main/')+quote(target)
        return target_url+query+fragment
    return url

def navigation(current):
    """Build site links with the current page marked active.

    Parameters
    ----------
    current : str
        Page key used to mark the active navigation item.

    Returns
    -------
    str
        Navigation markup with an active page marker.
    """
    active = 'approach' if current=='methodology' else 'developer-guide' if current in {'architecture','validation'} else current
    return ''.join(f'<a href="{key}.html"'+(' aria-current="page"' if key==active else '')+f'>{E(label)}</a>' for key,label in NAV)

def render(name):
    """Convert a Markdown page to HTML and apply the shared navigation and styles.

    Parameters
    ----------
    name : str
        Markdown page stem from the site configuration.

    Returns
    -------
    str
        Standalone page markup with local navigation and rewritten links.
    """
    source=(DOCS/f'{name}.md').read_text(encoding='utf-8')
    title=source.splitlines()[0].removeprefix('# ')
    if name=='index':
        source=source.split('\n## Documentation\n')[0]
    result=subprocess.run(['pandoc','--from=gfm','--to=html5','--wrap=none'],input=source,text=True,capture_output=True,check=True)
    body=re.sub(r'\b(href|src)="([^"]+)"',lambda m:f'{m[1]}="{E(url_for(m[2],m[1]),quote=True)}"',result.stdout)
    if name=='index':
        cards=''.join(
            f'<section class="doc-card">'
            f'<span class="doc-card-icon icon-{key}" aria-hidden="true"></span>'
            f'<h3>{E(label)}</h3>'
            f'<p>{E(CONFIG["nav_descriptions"][key])}</p>'
            f'<a class="doc-card-link" href="{key}.html">{E(CONFIG["nav_actions"][key])}</a>'
            f'</section>'
            for key,label in NAV if key!='index'
        )
        directory=f'<section class="start" aria-label="Documentation sections"><h2>Explore the documentation</h2><div class="cards">{cards}</div></section>'
        # Show the documentation navigation directly after the introduction.
        intro, separator, remainder = body.partition('</p>')
        body = intro + separator + directory + remainder if separator else directory + body
    toc=re.findall(r'<h2 id="([^"]+)">(.*?)</h2>',body,re.S)
    toc_links=''.join(f'<li><a href="#{E(i)}">{re.sub("<[^>]+>","",t)}</a></li>' for i,t in toc)
    sidebar=(f'<aside class="outline" aria-label="On this page"><div>On this page</div><ul>{toc_links}</ul></aside>' if name!='index' and toc else '')
    layout='article-grid' if sidebar else 'article-single'
    labels=dict(NAV)
    order=[k for k,_ in NAV]
    related=''
    if name in order:
        i=order.index(name)
        previous=f'<a href="{order[i-1]}.html"><small>Previous</small>{E(labels[order[i-1]])}</a>' if i>0 else '<span></span>'
        nxt=f'<a href="{order[i+1]}.html"><small>Next</small>{E(labels[order[i+1]])}</a>' if i+1<len(order) else '<span></span>'
        related=f'<nav aria-label="Adjacent pages" class="adjacent">{previous}{nxt}</nav>'
    else:
        parent='approach' if name=='methodology' else 'developer-guide'
        related=f'<nav aria-label="Back"><a href="{parent}.html">← Back to {E(labels[parent])}</a></nav>'
    page = f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="{E(CONFIG['summary'],quote=True)}">
  <title>{E(title)} | {E(CONFIG['short'])} Documentation</title>
  <link rel="stylesheet" href="{STYLE_FILE}">
</head>
<body class="{E(CONFIG['short'].lower())}">
  <a class="skip" href="#main">Skip to content</a>
  <header class="site-header">
    <div class="header-inner">
      <a class="brand" href="index.html"><span class="mark">{E(CONFIG['short'])}</span><span>{E(CONFIG['title'].split(' (')[0])}<small>Documentation</small></span></a>
      <div class="external"><a href="{E(REPO)}">GitHub repository ↗</a><a href="{E(CONFIG['app'])}">Live application ↗</a></div>
    </div>
    <nav class="navigation" aria-label="Primary navigation">{navigation(name)}</nav>
  </header>
  <main id="main" class="{layout}">
    <article>{body}{related}</article>
    {sidebar}
  </main>
  <footer><span>{E(CONFIG['title'])}</span><a href="{E(REPO)}/blob/main/docs/{name}.md">View page source on GitHub ↗</a></footer>
</body>
</html>
'''

    # Leave documentation navigation and in-page anchors in the current tab.
    # Open outbound links (including the live application and GitHub) separately.
    def open_external(match):
        """Open HTTP links separately while preserving local navigation."""
        tag = match.group(0)
        href = re.search(r'\bhref="([^"]+)"', tag)
        if href and urlsplit(html.unescape(href.group(1))).scheme in {'http', 'https'}:
            return tag[:-1] + ' target="_blank" rel="noopener noreferrer">'
        return tag

    return re.sub(r'<a\b[^>]*>', open_external, page)

if __name__ == '__main__':
    # Content-addressed CSS prevents stale styles after a Pages deployment.
    (DOCS / STYLE_FILE).write_bytes(STYLE_BYTES)
    for page in sorted(PAGES):
        (DOCS/f'{page}.html').write_text(render(page),encoding='utf-8')
    print(f'Rendered {len(PAGES)} documentation pages.')
