"""Self-contained interactive UMAP map (the paper's Sup Fig 2, extended).

The page embeds plotly.js and one JSON payload with every point. A dropdown
recolours by cluster / source / year / corpus by rebuilding one WebGL
(scattergl) trace per category, so legend clicks toggle categories. Clicking
a point opens its URL in a new tab.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from armap.faithful import as_list, groups_for
from armap.figures import CLUSTER_COLORS, EXTRA_COLORS, GROUP_COLORS, GROUP_NAMES

MODES = ("cluster", "source", "year", "corpus")
CORPUS_COLORS = {"v1_2022": "#4C72B0", "scrape_2026": "#DD8452"}
MAX_AUTHORS_SHOWN = 6


def _esc(value, limit: int | None = None) -> str:
    """HTML-escape a value for plotly hover text, optionally truncated."""
    text = "" if value is None or (isinstance(value, float) and value != value) else str(value)
    if limit and len(text) > limit:
        text = text[: limit - 1] + "…"
    return html.escape(text, quote=True)


NO_AUTHOR = "(no author listed)"


def _authors(cell) -> str:
    names = [n for n in as_list(cell) if str(n).strip()]
    if not names:
        return NO_AUTHOR
    shown = ", ".join(names[:MAX_AUTHORS_SHOWN])
    return shown + (f" +{len(names) - MAX_AUTHORS_SHOWN}" if len(names) > MAX_AUTHORS_SHOWN else "")


def _safe_url(url) -> str:
    """Only http(s) links are clickable."""
    text = "" if url is None or (isinstance(url, float) and url != url) else str(url).strip()
    return text if text.lower().startswith(("http://", "https://")) else ""


def hover_texts(df: pd.DataFrame, cluster_names: Sequence[str]) -> list[str]:
    """Escaped hover HTML: title, authors, date, source, cluster, corpus."""
    dates = pd.to_datetime(df["date_published"], utc=True, errors="coerce")
    corpus = df["corpus"] if "corpus" in df else pd.Series([""] * len(df), index=df.index)
    out = []
    for title, auth, d, src, cl, cor in zip(df["title"], df["authors"], dates, df["source"],
                                           cluster_names, corpus):
        day = d.strftime("%Y-%m-%d") if pd.notna(d) else "?"
        out.append(f"<b>{_esc(title, 140)}</b><br>{_esc(_authors(auth))}<br>{day} · "
                   f"{_esc(src)}<br>cluster: {_esc(cl)}<br>corpus: {_esc(cor)}")
    return out


def _palette(cats: list[str], mode: str) -> list[str]:
    """Colour per category for a colouring mode."""
    if mode == "year":
        import matplotlib

        cmap = matplotlib.colormaps["plasma"]
        n = max(len(cats) - 1, 1)
        return [matplotlib.colors.to_hex(cmap(i / n)) for i in range(len(cats))]
    if mode == "source":
        return [GROUP_COLORS.get(c, EXTRA_COLORS[i % len(EXTRA_COLORS)]) for i, c in enumerate(cats)]
    if mode == "corpus":
        return [CORPUS_COLORS.get(c, EXTRA_COLORS[i % len(EXTRA_COLORS)]) for i, c in enumerate(cats)]
    return [EXTRA_COLORS[i % len(EXTRA_COLORS)] for i, c in enumerate(cats)]


def _encode(values: Sequence[str], mode: str, order: Sequence[str] | None = None,
            colors: Mapping[str, str] | None = None) -> dict:
    """Categorical codes + names + colours for one mode."""
    vals = [str(v) for v in values]
    cats = list(order) if order is not None else sorted(set(vals))
    index = {c: i for i, c in enumerate(cats)}
    palette = _palette(cats, mode)
    if colors:
        palette = [colors.get(c, p) for c, p in zip(cats, palette)]
    return {"codes": [index[v] for v in vals], "names": cats, "colors": palette}


def _cluster_mode(labels: Sequence[int], names: Mapping[int, str] | None) -> tuple[dict, list[str]]:
    labels = [int(l) for l in labels]
    cats_int = sorted(set(labels))
    label_of = {c: (f"{c}: {names[c]}" if names and c in names else str(c)) for c in cats_int}
    colors = {label_of[c]: CLUSTER_COLORS.get(c, EXTRA_COLORS[c % len(EXTRA_COLORS)])
              for c in cats_int}
    per_point = [label_of[l] for l in labels]
    return _encode(per_point, "cluster", [label_of[c] for c in cats_int], colors), per_point


def build_payload(df: pd.DataFrame, coords: np.ndarray, cluster_labels: Sequence[int],
                  cluster_names: Mapping[int, str] | None = None) -> dict:
    """All point data and per-mode encodings as one JSON-able dict."""
    coords = np.asarray(coords, dtype=float)
    if len(coords) != len(df) or len(cluster_labels) != len(df):
        raise ValueError("df, coords and cluster_labels must have the same length")
    cluster_enc, per_point = _cluster_mode(cluster_labels, cluster_names)
    groups = groups_for(df)
    years = pd.to_datetime(df["date_published"], utc=True, errors="coerce").dt.year
    year_str = [str(int(y)) if pd.notna(y) else "unknown" for y in years]
    corpus = df["corpus"].fillna("unknown").astype(str) if "corpus" in df else ["unknown"] * len(df)
    return {
        "n": int(len(df)),
        "x": np.round(coords[:, 0], 4).tolist(),
        "y": np.round(coords[:, 1], 4).tolist(),
        "url": [_safe_url(u) for u in df["url"]],
        "hover": hover_texts(df, per_point),
        "modes": {
            "cluster": cluster_enc,
            "source": _encode(groups, "source"),
            "year": _encode(year_str, "year"),
            "corpus": _encode(list(corpus), "corpus"),
        },
    }


_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
 body { margin: 0; font-family: Arial, Helvetica, sans-serif; }
 #bar { padding: 6px 10px; font-size: 13px; border-bottom: 1px solid #ddd; }
 #map { width: 100vw; height: calc(100vh - 36px); }
</style>
<script>__PLOTLYJS__</script>
</head>
<body>
<div id="bar"><b>__TITLE__</b> &nbsp; colour by
 <select id="mode">__OPTIONS__</select>
 &nbsp; <span id="count"></span> &nbsp; <span style="color:#777">click a point to open it; click legend entries to hide/show</span>
</div>
<div id="map"></div>
<script id="armap-data" type="application/json">__DATA__</script>
<script>
(function () {
  var D = JSON.parse(document.getElementById('armap-data').textContent);
  var gd = document.getElementById('map');
  function traces(mode) {
    var enc = D.modes[mode], groups = enc.names.map(function () { return []; });
    for (var i = 0; i < D.n; i++) { groups[enc.codes[i]].push(i); }
    return enc.names.map(function (name, c) {
      var idx = groups[c];
      return {
        type: 'scattergl', mode: 'markers', name: name + ' (' + idx.length + ')',
        x: idx.map(function (i) { return D.x[i]; }),
        y: idx.map(function (i) { return D.y[i]; }),
        text: idx.map(function (i) { return D.hover[i]; }),
        customdata: idx.map(function (i) { return D.url[i]; }),
        hovertemplate: '%{text}<extra></extra>',
        marker: { color: enc.colors[c], size: __SIZE__, opacity: 0.8 }
      };
    });
  }
  var layout = {
    margin: { l: 10, r: 10, t: 34, b: 10 }, hovermode: 'closest', dragmode: 'pan',
    xaxis: { showticklabels: false, zeroline: false, showgrid: false, title: 'dim 1' },
    yaxis: { showticklabels: false, zeroline: false, showgrid: false, title: 'dim 2' },
    showlegend: true, legend: { itemsizing: 'constant' }, hoverlabel: { align: 'left' }
  };
  var config = { responsive: true, scrollZoom: true, displaylogo: false };
  function draw(mode) { Plotly.react(gd, traces(mode), layout, config); }
  document.getElementById('count').textContent = D.n + ' documents';
  var sel = document.getElementById('mode');
  sel.addEventListener('change', function () { draw(sel.value); });
  Plotly.newPlot(gd, traces(sel.value), layout, config).then(function () {
    gd.on('plotly_click', function (ev) {
      var url = ev.points && ev.points[0] && ev.points[0].customdata;
      if (url && /^https?:\\/\\//i.test(url)) { window.open(url, '_blank', 'noopener'); }
    });
  });
})();
</script>
</body>
</html>
"""


def _json_for_script(payload: dict) -> str:
    """JSON safe to embed inside a <script> element."""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def build_interactive_map(df: pd.DataFrame, coords: np.ndarray, cluster_labels: Sequence[int],
                          out_html: Path | str, cluster_names: Mapping[int, str] | None = None,
                          title: str = "AI alignment research map",
                          default_mode: str = "cluster") -> Path:
    """Write one self-contained plotly HTML for the given documents and 2-D coordinates."""
    from plotly.offline import get_plotlyjs

    payload = build_payload(df, coords, cluster_labels, cluster_names)
    size = float(np.clip(12000 / max(len(df), 1), 2.5, 7))
    options = "".join(
        f'<option value="{m}"{" selected" if m == default_mode else ""}>{m}</option>'
        for m in MODES)
    page = (_TEMPLATE.replace("__TITLE__", html.escape(title))
            .replace("__OPTIONS__", options)
            .replace("__SIZE__", f"{size:.1f}"))
    page = page.replace("__PLOTLYJS__", get_plotlyjs().replace("</script", "<\\/script"))
    page = page.replace("__DATA__", _json_for_script(payload))
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def read_payload(html_text: str) -> dict:
    """Extract the embedded point payload from a written map (for tests and audits)."""
    start = html_text.index('<script id="armap-data" type="application/json">')
    start = html_text.index(">", start) + 1
    end = html_text.index("</script>", start)
    return json.loads(html_text[start:end])


# --------------------------------------------------------------------------- compact map

ROUTE_COLORS = {"v1_af": "#7B4FA6", "af_member_new": "#C3A6E0", "v1_level0": "#2E7D32",
                "v1_classifier": "#8CCF7E", "stampy_curated": "#00897B",
                "classifier_csai": "#C8D96F", "classifier_forum": "#E39B4B",
                "v1_classifier_pos": "#8CCF7E"}
COMPACT_MODES = ("cluster", "source", "year", "corpus", "route")
MODE_LABELS = {"cluster": "cluster", "source": "source", "year": "year", "corpus": "corpus",
               "route": "admission route"}
TITLE_CHARS = 150
AUTHORS_SHOWN = 3
# Forum posts: prefix + post id and slug (the record's canonical URL; the slug is kept
# whenever the record has one). arXiv: prefix + the whole id, which for old-style ids
# contains a slash ("cs/0101001", "math.GT/0309136").
_URL_SPLIT = r"^(?:(https?://[^/]+/posts/)([^?#]+)|(https?://[^/]+/abs/)([^?#]+))"
YEAR_FLOOR = 2015


def _short_authors(cell) -> str:
    names = [n for n in as_list(cell) if str(n).strip()]
    if not names:
        return NO_AUTHOR
    shown = ", ".join(n.replace("_", " ") for n in names[:AUTHORS_SHOWN])
    return shown + (f" +{len(names) - AUTHORS_SHOWN}" if len(names) > AUTHORS_SHOWN else "")


def split_urls(urls: Sequence) -> tuple[list[str], list[int], list[str]]:
    """Prefix table, prefix code and remainder per URL.

    Forum and arXiv URLs become prefix + "post id/slug" / arXiv id, so the full
    canonical URL is rebuilt; other http(s) URLs are kept whole under the empty
    prefix. Non-http URLs become ''.
    """
    import re

    pat = re.compile(_URL_SPLIT)
    prefixes = [""]
    index = {"": 0}
    codes, rests = [], []
    for u in urls:
        u = _safe_url(u)
        m = pat.match(u)
        if m is None:
            p, rest = "", u
        elif m.group(1) is not None:
            p, rest = m.group(1), m.group(2)
        else:
            p, rest = m.group(3), m.group(4)
        if p not in index:
            index[p] = len(prefixes)
            prefixes.append(p)
        codes.append(index[p])
        rests.append(rest)
    return prefixes, codes, rests


def compact_payload(df: pd.DataFrame, coords: np.ndarray, cluster_labels: Sequence[int],
                    cluster_names: Mapping[int, str] | None = None,
                    route_col: str = "admission_route",
                    extra_clusterings: Sequence[tuple[str, str, Sequence[int], Mapping[int, str]]] = ()
                    ) -> dict:
    """Column-wise payload: coordinates in centi-units, short strings, categorical codes.

    ``extra_clusterings`` = [(mode key, menu label, labels, names), ...] adds further
    cluster colourings (e.g. the elbow-k partition) after the headline one.
    """
    coords = np.asarray(coords, dtype=float)
    if len(coords) != len(df) or len(cluster_labels) != len(df):
        raise ValueError("df, coords and cluster_labels must have the same length")
    cluster_enc, _ = _cluster_mode(cluster_labels, cluster_names)
    extra = []
    for key, label, labs, names in extra_clusterings:
        if len(labs) != len(df) or key in MODE_LABELS:
            raise ValueError(f"extra clustering {key!r}: wrong length or reserved key")
        extra.append((key, label, _cluster_mode(labs, names)[0]))
    group_names = [GROUP_NAMES.get(g, g) for g in groups_for(df)]
    dates = pd.to_datetime(df["date_published"], utc=True, errors="coerce")
    years = dates.dt.year
    year_str = [("unknown" if pd.isna(y) else f"before {YEAR_FLOOR}" if y < YEAR_FLOOR
                 else str(int(y))) for y in years]
    seen_years = set(year_str)
    year_order = [c for c in [f"before {YEAR_FLOOR}"]
                  + [str(y) for y in range(YEAR_FLOOR, int(np.nanmax(years)) + 1)] + ["unknown"]
                  if c in seen_years]
    corpus = (df["corpus"].fillna("unknown").astype(str).tolist() if "corpus" in df
              else ["unknown"] * len(df))
    routes = (df[route_col].fillna("none").astype(str).tolist() if route_col in df
              else ["none"] * len(df))
    prefixes, ucode, urest = split_urls(df["url"])
    src_order = [GROUP_NAMES[g] for g in ["AF", "LW", "EAF", "arXiv", "other"]
                 if GROUP_NAMES[g] in set(group_names)]
    src_colors = {GROUP_NAMES[g]: c for g, c in GROUP_COLORS.items()}
    route_order = [r for r in ROUTE_COLORS if r in set(routes)] + sorted(set(routes) - set(ROUTE_COLORS))
    return {
        "n": int(len(df)),
        "x": np.round(coords[:, 0] * 100).astype(int).tolist(),
        "y": np.round(coords[:, 1] * 100).astype(int).tolist(),
        "title": [_esc(t, TITLE_CHARS) for t in df["title"]],
        "authors": [_esc(_short_authors(a)) for a in df["authors"]],
        "date": [d.strftime("%Y-%m-%d") if pd.notna(d) else "?" for d in dates],
        "url_prefixes": prefixes, "url_code": ucode, "url_rest": urest,
        "modes": {
            "cluster": cluster_enc,
            **{key: enc for key, _, enc in extra},
            "source": _encode(group_names, "source", src_order, src_colors),
            "year": _encode(year_str, "year", year_order),
            "corpus": _encode(corpus, "corpus", sorted(set(corpus)), CORPUS_COLORS),
            "route": _encode(routes, "route", route_order, ROUTE_COLORS),
        },
        "mode_labels": {**MODE_LABELS, **{key: label for key, label, _ in extra}},
        "cluster_modes": ["cluster"] + [key for key, _, _ in extra],
    }


_COMPACT_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
 html, body { height: 100%; }
 body { margin: 0; font-family: Arial, Helvetica, sans-serif; display: flex;
        flex-direction: column; overflow: hidden; }
 #bar { padding: 6px 10px; font-size: 13px; border-bottom: 1px solid #ddd; display: flex;
        gap: 6px 14px; align-items: center; flex-wrap: wrap; flex: 0 0 auto; }
 #bar input { width: 240px; padding: 2px 4px; }
 #map { width: 100%; flex: 1 1 auto; min-height: 0; }
 .hint { color: #777; }
</style>
<script>__PLOTLYJS__</script>
</head>
<body>
<div id="bar"><b>__TITLE__</b>
 <label>colour by <select id="mode">__OPTIONS__</select></label>
 <label>highlight titles containing <input id="search" type="search" placeholder="e.g. interpretability"></label>
 <span id="count"></span>
 <span class="hint">hover for details &middot; click a point to open it &middot; click a legend entry to hide/show it, double-click to isolate</span>
</div>
<div id="map"></div>
<script id="armap-data" type="application/json">__DATA__</script>
<script>
(function () {
  var D = JSON.parse(document.getElementById('armap-data').textContent);
  var gd = document.getElementById('map');
  var M = D.modes, n = D.n, i;
  var X = new Array(n), Y = new Array(n), lower = new Array(n), hover = new Array(n);
  // titles are HTML-escaped for the hover; search runs on the decoded text
  var dec = document.createElement('textarea');
  for (i = 0; i < n; i++) {
    dec.innerHTML = D.title[i];
    X[i] = D.x[i] / 100; Y[i] = D.y[i] / 100; lower[i] = dec.value.toLowerCase();
    var cl = '';
    for (var c = 0; c < D.cluster_modes.length; c++) {
      var key = D.cluster_modes[c];
      cl += '<br>' + D.mode_labels[key] + ': ' + M[key].names[M[key].codes[i]];
    }
    hover[i] = '<b>' + D.title[i] + '</b><br>' + D.authors[i] + '<br>' + D.date[i] + ' · ' +
      M.source.names[M.source.codes[i]] + cl +
      '<br>corpus: ' + M.corpus.names[M.corpus.codes[i]] + ' · route: ' +
      M.route.names[M.route.codes[i]];
  }
  function url(j) { return D.url_prefixes[D.url_code[j]] + D.url_rest[j]; }
  function esc(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&#34;');
  }
  var query = '', matches = [];
  function pick(idx) {
    return {
      x: idx.map(function (j) { return X[j]; }), y: idx.map(function (j) { return Y[j]; }),
      text: idx.map(function (j) { return hover[j]; }), customdata: idx
    };
  }
  function traces(mode) {
    var enc = M[mode], groups = enc.names.map(function () { return []; });
    for (var j = 0; j < n; j++) { groups[enc.codes[j]].push(j); }
    var out = enc.names.map(function (name, c) {
      var p = pick(groups[c]);
      return {
        type: 'scattergl', mode: 'markers', name: name + ' (' + groups[c].length + ')',
        x: p.x, y: p.y, text: p.text, customdata: p.customdata,
        hovertemplate: '%{text}<extra></extra>',
        marker: { color: enc.colors[c], size: __SIZE__, opacity: query ? 0.12 : 0.75 }
      };
    });
    if (query) {
      var p = pick(matches);
      out.push({
        type: 'scattergl', mode: 'markers',
        // guillemets, not quotes: a query may itself contain double quotes
        name: 'title contains \u00ab' + esc(query) + '\u00bb (' + matches.length + ')',
        x: p.x, y: p.y, text: p.text, customdata: p.customdata,
        hovertemplate: '%{text}<extra></extra>',
        marker: { color: '#d62728', size: 7, opacity: 1, line: { color: '#000', width: 1 } }
      });
    }
    return out;
  }
  var layout = {
    margin: { l: 10, r: 10, t: 34, b: 10 }, hovermode: 'closest', dragmode: 'pan',
    xaxis: { showticklabels: false, zeroline: false, showgrid: false, title: 'UMAP dim 1' },
    yaxis: { showticklabels: false, zeroline: false, showgrid: false, title: 'UMAP dim 2' },
    showlegend: true, legend: { itemsizing: 'constant' }, hoverlabel: { align: 'left' }, uirevision: 'keep'
  };
  var config = { responsive: true, scrollZoom: true, displaylogo: false };
  var sel = document.getElementById('mode'), box = document.getElementById('search');
  var count = document.getElementById('count');
  function label() {
    count.textContent = n + ' documents' + (query ? ', ' + matches.length + ' title matches' : '');
  }
  function draw() { Plotly.react(gd, traces(sel.value), layout, config); label(); }
  sel.addEventListener('change', draw);
  var timer = null;
  box.addEventListener('input', function () {
    clearTimeout(timer);
    timer = setTimeout(function () {
      query = box.value.trim().toLowerCase();
      matches = [];
      if (query) {
        for (var j = 0; j < n; j++) { if (lower[j].indexOf(query) >= 0) { matches.push(j); } }
      }
      draw();
    }, 250);
  });
  var initial = new URLSearchParams(window.location.search);
  if (initial.get('mode') && M[initial.get('mode')]) { sel.value = initial.get('mode'); }
  if (initial.get('q')) {
    box.value = initial.get('q'); query = box.value.trim().toLowerCase();
    for (var j = 0; j < n; j++) { if (lower[j].indexOf(query) >= 0) { matches.push(j); } }
  }
  label();
  Plotly.newPlot(gd, traces(sel.value), layout, config).then(function () {
    gd.on('plotly_click', function (ev) {
      var pt = ev.points && ev.points[0];
      if (!pt || pt.customdata === undefined || pt.customdata === null) { return; }
      var u = url(pt.customdata);
      if (u && /^https?:\/\//i.test(u)) { window.open(u, '_blank', 'noopener'); }
    });
  });
})();
</script>
</body>
</html>
"""


def build_alignment_map(df: pd.DataFrame, coords: np.ndarray, cluster_labels: Sequence[int],
                        out_html: Path | str, cluster_names: Mapping[int, str] | None = None,
                        title: str = "AI alignment research map", default_mode: str = "cluster",
                        route_col: str = "admission_route",
                        extra_clusterings: Sequence[tuple[str, str, Sequence[int], Mapping[int, str]]] = ()
                        ) -> Path:
    """Self-contained compact map: column-wise data, hover text built in the browser, a
    dropdown (cluster [+ extra clusterings] / source / year / corpus / admission route),
    title search, click-to-open."""
    from plotly.offline import get_plotlyjs

    payload = compact_payload(df, coords, cluster_labels, cluster_names, route_col,
                              extra_clusterings)
    size = float(np.clip(12000 / max(len(df), 1), 2.5, 7))
    options = "".join(
        f'<option value="{m}"{" selected" if m == default_mode else ""}>'
        f'{html.escape(payload["mode_labels"][m])}</option>' for m in payload["modes"])
    page = (_COMPACT_TEMPLATE.replace("__TITLE__", html.escape(title))
            .replace("__OPTIONS__", options)
            .replace("__SIZE__", f"{size:.1f}"))
    page = page.replace("__PLOTLYJS__", get_plotlyjs().replace("</script", "<\\/script"))
    page = page.replace("__DATA__", _json_for_script(payload))
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def payload_urls(payload: dict) -> list[str]:
    """Full URL per point of a compact payload."""
    p = payload["url_prefixes"]
    return [p[c] + r for c, r in zip(payload["url_code"], payload["url_rest"])]
