#!/usr/bin/env python3
"""本地预览单篇文章,不需要 Ruby/Jekyll。

用法:
    python3 tools/preview.py 芯片生态/_posts/2026-11-12-cuda-ecosystem-deep-dive.md
    python3 tools/preview.py <md 文件> --serve      # 顺便起个本地服务器

生成的 HTML 放在 _preview/ 下,结构模仿 minima 的 post 布局,
套用 assets/css/site.css 与 _includes/custom-head.html 里的脚本,
并解析 {% include tip.html id="..." %} 与 {% post_url ... %}。
渲染器是 python-markdown,与 kramdown 有极小差异,仅供看样式用。
"""
import os
import re
import sys
import html
import subprocess

import markdown
from markdown.extensions.toc import slugify_unicode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "_preview")


def load_glossary():
    """解析 _data/glossary.yml(格式固定:key / term / desc: >- / 单行正文)。"""
    path = os.path.join(ROOT, "_data", "glossary.yml")
    if not os.path.exists(path):
        return {}
    entries, key, field = {}, None, None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if not line.startswith(" "):
                key = line.split(":")[0].strip()
                entries[key] = {"term": key, "desc": ""}
                field = None
            elif key:
                stripped = line.strip()
                if stripped.startswith("term:"):
                    entries[key]["term"] = stripped[5:].strip()
                    field = None
                elif stripped.startswith("desc:"):
                    rest = stripped[5:].strip()
                    field = "desc"
                    entries[key]["desc"] = "" if rest in (">-", ">", "|", "|-") else rest
                elif field == "desc":
                    sep = " " if entries[key]["desc"] else ""
                    entries[key]["desc"] += sep + stripped
    return entries


def render_tip(match, glossary):
    args = dict(re.findall(r'(\w+)="([^"]*)"', match.group(0)))
    entry = glossary.get(args.get("id", ""), {})
    term = args.get("term") or entry.get("term") or args.get("id", "")
    desc = args.get("desc") or entry.get("desc", "")
    if not desc:
        return term
    cls = "tip tip-right" if "right=true" in match.group(0) else "tip"
    return ('<span class="%s" tabindex="0">%s<span class="tip-body">%s</span></span>'
            % (cls, term, desc))


def resolve_liquid(text, glossary):
    text = re.sub(r"\{%-?\s*include\s+tip\.html[^%]*%\}",
                  lambda m: render_tip(m, glossary), text)
    text = re.sub(r"\{%-?\s*post_url\s+([^\s%]+)\s*-?%\}", r"#\1", text)
    text = re.sub(r"\{%-?\s*(raw|endraw)\s*-?%\}", "", text)
    return text


def head_extras():
    """取 custom-head.html 的内容,把 Liquid 过滤器换成静态路径。"""
    path = os.path.join(ROOT, "_includes", "custom-head.html")
    with open(path, encoding="utf-8") as fh:
        head = fh.read()
    return re.sub(r"\{\{\s*'([^']+)'\s*\|\s*relative_url\s*\}\}", r"\1", head)


def split_front_matter(raw):
    if raw.startswith("---"):
        end = raw.index("\n---", 3)
        front = raw[3:end]
        body = raw[end + 4:]
    else:
        front, body = "", raw
    meta = {}
    for line in front.split("\n"):
        if ":" in line and not line.startswith(" "):
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"')
    return meta, body


PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%(title)s(预览)</title>
%(head)s
</head>
<body>
<header class="site-header"><div class="wrapper">
  <a class="site-title" href="/_preview/">本地预览</a>
  <nav class="site-nav"><div class="trigger"><a class="page-link" href="/">首页</a></div></nav>
</div></header>
<main class="page-content"><div class="wrapper">
<article class="post h-entry">
  <header class="post-header">
    <h1 class="post-title p-name">%(title)s</h1>
    <p class="post-meta">%(date)s · 本地预览,非正式渲染</p>
  </header>
  <div class="post-content e-content">%(body)s</div>
</article>
</div></main>
</body></html>
"""


def build(md_path):
    with open(md_path, encoding="utf-8") as fh:
        meta, body = split_front_matter(fh.read())

    body = resolve_liquid(body, load_glossary())
    md = markdown.Markdown(
        extensions=["tables", "fenced_code", "toc", "attr_list"],
        # kramdown 的中文标题会保留汉字作锚点,这里对齐它
        extension_configs={"toc": {"slugify": slugify_unicode}},
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, os.path.basename(md_path).replace(".md", ".html"))
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(PAGE % {
            "title": html.escape(meta.get("title", os.path.basename(md_path))),
            "date": html.escape(meta.get("date", "")),
            "head": head_extras(),
            "body": md.convert(body),
        })
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        return 1
    out = build(args[0])
    rel = os.path.relpath(out, ROOT)
    print("已生成 %s" % rel)

    if "--serve" in sys.argv:
        url = "http://localhost:4321/%s" % rel
        print("打开 %s  (Ctrl+C 停止)" % url)
        subprocess.call(["open", url])
        os.chdir(ROOT)
        subprocess.call([sys.executable, "-m", "http.server", "4321"])
    else:
        print("用浏览器打开:file://%s" % out)
        print("样式和图片需要走服务器,建议加 --serve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
