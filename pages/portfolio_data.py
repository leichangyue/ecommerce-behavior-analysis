"""Overview, quality audit, and descriptive analysis pages."""

import pandas as pd
import streamlit as st

from notebook.portfolio_charts import CHARTS
from notebook.project_data import FEATURES, LABELS, NUMERIC, TARGET
from utils.portfolio_ui import chart_frame, evidence, evidence_pair, heading, panel_heading, snapshot

CHART_NOTES = {
    "客户年限与累计购买": "横轴按入驻年限分组，纵轴为组内累计购买次数均值。各组是同一份快照中的不同记录。",
    "客户层级购买结果": "各层级的购买成功数除以该层级有效记录数。参考线是当前筛选范围内的整体占比，由所有记录共同计算。比较两个层级时，用百分点表示占比差，并结合各层级的样本量。",
    "常购品类构成": "使用常购品类字段计数，每条客户记录计一次。面积代表记录构成。",
    "来源渠道与设备": "每格独立计算购买成功占比。悬停查看样本数，结合样本量比较差异。",
    "地区、渠道与设备": "连线宽度代表相邻字段组合的记录数，用于阅读人群结构。",
    "最近购买间隔分布": "箱体覆盖中间 50% 的记录。用中位数和分布重叠一起判断两组差异。",
    "渠道样本量": "每条记录按来源渠道计入一个类别。横轴是样本数，可用来核对渠道购买成功占比的分母。样本量大的渠道通常更影响总体占比，样本较小的渠道适合先分设备复查。",
}
CHART_CUES = {
    "客户年限与累计购买": "按入驻年限比较历史购买次数",
    "客户层级购买结果": "比较各层级与当前总体的占比差",
    "常购品类构成": "查看不同品类的客户记录构成",
    "来源渠道与设备": "按渠道和设备交叉查看购买状态",
    "地区、渠道与设备": "读取相邻维度的记录分布",
    "最近购买间隔分布": "同时比较两组的中位数和分布",
    "渠道样本量": "和购买占比配对阅读，核对样本规模",
}


def render_chart_row(section, titles, frame, key):
    with st.container(key=key):
        heading_area, help_area = st.columns([3, 1], vertical_alignment="center")
        heading_area.header(section)
        with help_area, st.container(horizontal=True, horizontal_alignment="right"):
            with st.popover("图表说明", icon=":material/info:"):
                for title in titles:
                    st.markdown(f"**{title}**")
                    st.write(CHART_NOTES[title])
        areas = st.columns(len(titles), gap="medium", border=True)
        for area, title in zip(areas, titles):
            with area:
                panel_heading(title, CHART_CUES[title])
                chart, _, finding = CHARTS[title][0](frame)
                chart_frame(chart, 320, title)
                evidence("图表发现", finding)


def overview():
    data, audit = snapshot()
    total = len(data)
    positive = int(data[TARGET].sum())
    proportion = positive / total
    st.html(f"""
    <section class="commerce-hero" aria-label="项目总览">
      <div>
        <h1>电商用户行为分析</h1>
        <p>理解渠道与用户分群，比较购买分类模型，再查看单条预测的解释。</p>
      </div>
      <div class="commerce-breakdown">
        <p>数据集购买状态 · {total:,} 条有效记录</p>
        <div class="commerce-split" role="img" aria-label="购买成功占比 {proportion:.1%}">
          <span style="inline-size:{proportion:.3%}"></span>
        </div>
        <div class="commerce-numbers">
          <span><strong>{positive:,}</strong>购买成功 · {proportion:.1%}</span>
          <span><strong>{total-positive:,}</strong>未购买 · {1-proportion:.1%}</span>
        </div>
      </div>
    </section>""")
    for area, (label, value, detail) in zip(st.columns(4), [
        ("有效快照", f"{total:,}", f"保留率 {total / audit['raw_rows']:.1%}"),
        ("购买成功占比", f"{proportion:.1%}", f"购买成功 {positive:,} 条"),
        ("忠诚计划覆盖", f"{data['LoyaltyProgram'].mean():.1%}", "有效客户快照"),
        ("最近购买间隔", f"{data['LastPurchaseDaysAgo'].median():g} 天", "样本中位数"),
    ]):
        with area, st.container(border=True):
            st.metric(label, value)
            st.caption(detail)
    st.subheader("值得继续查看的差异")
    summary = data.groupby("CustomerSegment", observed=True)[TARGET].mean().sort_values()
    medians = data.groupby(TARGET)["LastPurchaseDaysAgo"].median()
    evidence_pair(
        ("层级差异", f"{summary.index[-1]} 较 {summary.index[0]} 高 {(summary.iloc[-1] - summary.iloc[0]) * 100:.1f} 个百分点。进入行为洞察可按地区和设备拆开比较。"),
        ("购买间隔", f"购买成功记录的中位数为 {medians.loc[1]:g} 天，未购买记录为 {medians.loc[0]:g} 天。可以在模型解释页查看该字段的贡献分布。"),
    )
    render_chart_row("客户层级与渠道", ("客户层级购买结果", "渠道样本量"), data, "overview_charts")
    st.caption("数据来源为 Customer Purchase Behavior Dataset。当前记录为客户快照，时间窗口、交易金额和访问事件未随数据提供。")


def data_quality():
    data, audit = snapshot()
    heading("数据质量", "逐字段检查原始记录，再追溯每一类清洗决定。")
    left, middle, right = st.columns(3)
    left.metric("有效记录", f"{audit['clean_rows']:,}")
    middle.metric("非法记录", f"{audit['invalid_rows']:,}")
    right.metric("移除重复", f"{audit['duplicates_removed']:,}")
    details = pd.DataFrame([
        {"字段": field, "业务含义": LABELS[field], "用途": "目标" if field == TARGET else ("数值" if field in NUMERIC else "类别"),
         "缺失": audit["missing_by_field"][field],
         "非法值": audit["invalid_target"] if field == TARGET else audit["invalid_by_feature"][field],
         "有效不同值": int(data[field].nunique())}
        for field in (*FEATURES, TARGET)
    ])
    counts = details.sort_values("非法值", ascending=False)
    largest = counts.iloc[0]
    evidence("清洗重点", f"最常见的异常字段是「{largest['业务含义']}」，涉及 {largest['非法值']:,} 条记录。清洗前后购买成功占比为 {audit['raw_positive_share']:.2%} 和 {data[TARGET].mean():.2%}。")
    dictionary, preview = st.tabs(["字段字典与清洗规则", "清洗后样本"])
    with dictionary:
        st.dataframe(details, width="stretch", hide_index=True)
        st.markdown(
        "类别字段去掉首尾空格并统一约定格式。年龄限 15–100 岁，满意度限 1–5，"
        "忠诚计划和购买状态限 0 或 1。次数与天数使用非负整数。"
        "缺失或非法记录在建模前剔除，同一标准化记录的完全重复项只保留一条。"
        )
        st.caption("同一条记录可能命中多个字段规则。")
    with preview:
        st.dataframe(data.head(30).rename(columns=LABELS), width="stretch", hide_index=True)
    st.download_button("下载字段审计 CSV", details.to_csv(index=False).encode("utf-8-sig"), "数据字段审计.csv", "text/csv")


def insights():
    frame, _ = snapshot()
    heading("行为洞察", "用地区、来源渠道和客户层级查看当前人群的结构与购买状态。")
    with st.container(border=True):
        choices = []
        for box, field in zip(st.columns(4), ("Region", "ReferralSource", "CustomerSegment", "PreferredDevice")):
            choices.append((field, box.multiselect(LABELS[field], sorted(frame[field].unique()),
                                                   placeholder="全部", key=f"insight_{field}")))
    for field, selected in choices:
        if selected:
            frame = frame[frame[field].isin(selected)]
    if frame.empty:
        st.info("当前筛选没有匹配记录，放宽一个条件后再试。")
        return
    a, b = st.columns(2)
    a.metric("当前样本", f"{len(frame):,}")
    b.metric("购买成功占比", f"{frame[TARGET].mean():.1%}")
    views = {
        "购买与渠道": ("客户层级购买结果", "来源渠道与设备", "最近购买间隔分布", "渠道样本量"),
        "人群与构成": ("客户年限与累计购买", "常购品类构成", "地区、渠道与设备"),
    }
    view = st.radio("分析主题", list(views), horizontal=True)
    names = views[view]
    sections = ("购买表现", "分布与样本量") if view == "购买与渠道" else ("客户与品类构成", "渠道流向")
    for index, section in enumerate(sections):
        start = index * 2
        render_chart_row(section, names[start:start + 2], frame, f"insight_row_{start}")
    with st.container(horizontal=True, horizontal_alignment="center"), st.container(border=True, width=920, key="cohort_tools"):
        compare, followup = st.tabs(["人群对比", "后续分析"])
        with compare:
            compare_segments(frame)
        with followup:
            st.markdown(
                "**先核对样本量。** 查看同一渠道的设备分布，再判断较高的购买占比是否来自一个很小的样本组。\n\n"
                "**再对照客群构成。** 固定地区或渠道，比对客户层级，观察占比差是否在不同切片中仍然存在。\n\n"
                "**最后用时间数据做验证。** 若要判断一次触达是否增加购买，需要记录触达时间和后续结果。"
            )


def compare_segments(frame):
    dimension = st.selectbox("比较维度", ["ReferralSource", "CustomerSegment", "PreferredDevice"], format_func=LABELS.get, width=230)
    levels = sorted(frame[dimension].unique())
    if len(levels) < 2:
        st.info("当前范围只有一组，放宽筛选后可比较两组。")
        return
    left, difference, right = st.columns([1, 0.8, 1], gap="small", border=True)
    first = left.selectbox("人群 A", levels)
    second = right.selectbox("人群 B", levels, index=1)
    rates = []
    for area, label in ((left, first), (right, second)):
        records = frame.loc[frame[dimension].eq(label)]
        rate = records[TARGET].mean()
        rates.append(rate)
        area.metric("购买成功占比", f"{rate:.1%}")
        area.caption(f"{len(records):,} 条记录 · 最近购买间隔中位数 {records['LastPurchaseDaysAgo'].median():g} 天")
    with difference:
        panel_heading("占比差", "人群 B 减人群 A")
        st.metric("差值（百分点）", f"{(rates[1] - rates[0]) * 100:+.2f}", label_visibility="collapsed")
        st.caption("结合两组样本量解读。")
