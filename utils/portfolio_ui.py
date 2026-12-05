"""Shared display helpers for the analysis workspace."""

import html

import streamlit as st
import streamlit.components.v1 as components

from notebook.project_data import ROOT, SOURCE, clean_snapshot


@st.cache_data(show_spinner=False)
def _snapshot(path, updated_at, audit_version):
    return clean_snapshot(path)


def snapshot():
    return _snapshot(SOURCE, SOURCE.stat().st_mtime_ns, "raw-positive-share-v2")


def heading(title, detail):
    st.title(title)
    st.caption(detail)


def panel_heading(title, detail):
    """Use a common first row for the title and reading cue in paired panels."""
    st.html(
        f'<header class="commerce-panel-heading"><h3>{html.escape(title)}</h3>'
        f'<p>{html.escape(detail)}</p></header>'
    )


def evidence_markup(title, message):
    return f'<div class="commerce-evidence"><strong>{html.escape(title)}</strong>{html.escape(message)}</div>'


def evidence(title, message):
    st.html(evidence_markup(title, message))


def evidence_pair(first, second):
    st.html(f'<div class="commerce-evidence-pair">{evidence_markup(*first)}{evidence_markup(*second)}</div>')


@st.cache_data(show_spinner=False)
def _echarts_runtime():
    path = ROOT / "static" / "portfolio-echarts" / "echarts.min.js"
    return path.read_text(encoding="utf-8").replace("</script", "<\\/script")


def chart_frame(chart, height, title):
    option = chart.dump_options().replace("<", "\\u003c")
    document = f"""<!doctype html><html lang="zh-CN"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{html.escape(title)}</title>
    <script>{_echarts_runtime()}</script>
    <style>html,body,#chart{{margin:0;width:100%;height:100%;}} body{{color:#23433e;font:14px system-ui;}}</style>
    </head><body><div id="chart" role="img" aria-label="{html.escape(title, quote=True)}"></div>
    <script>
    const node = document.getElementById("chart");
    if (typeof echarts === "undefined") {{
        node.textContent = "图表组件未加载，请刷新页面。";
    }} else {{
        const chart = echarts.init(node, null, {{renderer: "canvas"}});
        const option = {option};
        if (matchMedia("(prefers-reduced-motion: reduce)").matches) option.animation = false;
        chart.setOption(option);
        new ResizeObserver(() => chart.resize()).observe(node);
    }}
    </script></body></html>"""
    components.html(document, height=height, scrolling=False)
