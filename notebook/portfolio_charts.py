"""Seven descriptive charts based on the selected customer records."""

import pandas as pd
from pyecharts import options as opts
from pyecharts.charts import Bar, Boxplot, HeatMap, Line, Pie, Sankey

from notebook.project_data import TARGET

COLORS = ["#527eb8", "#cb8758", "#619b91", "#8c78b5", "#a6a567", "#5b96b5"]
TENURE_LABELS = ["0–<1 年", "1–<3 年", "3–<5 年", "5–<8 年", "8 年及以上"]
AXIS = opts.AxisOpts(axislabel_opts=opts.LabelOpts(color="#49615d"))


def rate_table(frame, field):
    stats = frame.groupby(field, observed=True)[TARGET].agg(["mean", "size"]).reset_index()
    stats["占比"] = (stats["mean"] * 100).round(2)
    return stats


def chart_defaults(chart, height=340):
    chart.options["color"] = COLORS
    chart.options["animationDuration"] = 380
    chart.options["textStyle"] = {"color": "#405653", "fontFamily": "system-ui, Microsoft YaHei, sans-serif"}
    chart.options["aria"] = {"enabled": True}
    return chart, height


def tenure_curve(frame):
    tenure = pd.cut(frame["CustomerTenureYears"], [0, 1, 3, 5, 8, float("inf")],
                    labels=TENURE_LABELS, right=False)
    avg = frame.groupby(tenure, observed=True)["NumberOfPurchases"].agg(["mean", "size"])
    chart = Line().add_xaxis(avg.index.tolist()).add_yaxis(
        "平均累计购买次数", avg["mean"].round(1).tolist(), symbol_size=9,
        label_opts=opts.LabelOpts(is_show=False), linestyle_opts=opts.LineStyleOpts(width=3),
    ).set_global_opts(legend_opts=opts.LegendOpts(is_show=False), tooltip_opts=opts.TooltipOpts(trigger="axis"),
                      xaxis_opts=AXIS, yaxis_opts=AXIS)
    top = avg["mean"].idxmax()
    return (*chart_defaults(chart), f"{top}组平均累计购买次数最高，为 {avg.loc[top, 'mean']:.1f} 次（{int(avg.loc[top, 'size']):,} 条记录）。不同年限组来自同一份快照。")


def segment_rates(frame):
    stats = rate_table(frame, "CustomerSegment").sort_values("占比")
    chart = Bar().add_xaxis(stats["CustomerSegment"].tolist()).add_yaxis(
        "购买成功占比 (%)", stats["占比"].tolist(), category_gap="58%",
        label_opts=opts.LabelOpts(position="top", formatter="{c}%"),
        markline_opts=opts.MarkLineOpts(data=[opts.MarkLineItem(y=round(frame[TARGET].mean() * 100, 2))],
                                       label_opts=opts.LabelOpts(is_show=False), is_silent=True),
    ).set_global_opts(legend_opts=opts.LegendOpts(is_show=False), tooltip_opts=opts.TooltipOpts(trigger="axis"),
                      xaxis_opts=AXIS, yaxis_opts=opts.AxisOpts(min_=0, max_=100, axislabel_opts=opts.LabelOpts(formatter="{value}%")))
    chart.options["series"][0]["barMaxWidth"] = 26
    high, low = stats.iloc[-1], stats.iloc[0]
    gap = high["占比"] - low["占比"]
    if len(stats) == 1:
        finding = f"{high.CustomerSegment} 的购买成功占比为 {high['占比']:.1f}%，分母为 {int(high['size']):,} 条记录。"
    else:
        finding = f"{high.CustomerSegment} 占比最高，为 {high['占比']:.1f}%（{int(high['size']):,} 条），较 {low.CustomerSegment} 高 {gap:.1f} 个百分点。层级差异值得结合渠道构成继续核对。"
    return (*chart_defaults(chart), finding)


def category_mix(frame):
    counts = frame["ProductCategory"].value_counts()
    chart = Pie().add("记录数", list(zip(counts.index, counts.tolist())), radius=["44%", "73%"],
                      center=["50%", "48%"], label_opts=opts.LabelOpts(formatter="{b}\n{d}%"))
    chart.set_global_opts(legend_opts=opts.LegendOpts(is_show=False))
    return (*chart_defaults(chart), f"{counts.index[0]} 在常购品类中记录最多，为 {counts.iloc[0]:,} 条，占 {counts.iloc[0] / len(frame):.1%}。口径为客户记录数。")


def channel_device(frame):
    stats = frame.groupby(["ReferralSource", "PreferredDevice"], observed=True)[TARGET].agg(["mean", "size"])
    sources = sorted(frame["ReferralSource"].unique())
    devices = sorted(frame["PreferredDevice"].unique())
    values = [[sources.index(source), devices.index(device), round(row["mean"] * 100, 1), int(row["size"])]
              for (source, device), row in stats.iterrows()]
    rates = [row[2] for row in values]
    reference = frame[TARGET].mean() * 100
    spread = max(1, *(abs(value - reference) for value in rates))
    low, high = round(reference - spread, 1), round(reference + spread, 1)
    chart = HeatMap().add_xaxis(sources).add_yaxis(
        "购买成功占比", devices, values,
        label_opts=opts.LabelOpts(is_show=True, formatter="{@[2]}%", color="#183b36"),
    ).set_global_opts(
        legend_opts=opts.LegendOpts(is_show=False),
        visualmap_opts=opts.VisualMapOpts(
            min_=low, max_=high, dimension=2, range_color=["#edbb7e", "#f5f3ee", "#75a9c9"],
            pos_top="8%", pos_right="0%", is_calculable=False,
        ),
        tooltip_opts=opts.TooltipOpts(formatter="购买成功 {@[2]}%<br>记录数 {@[3]}"),
    )
    chart.options["grid"] = {"left": 78, "right": 90, "top": 32, "bottom": 55, "containLabel": False}
    best = stats["mean"].idxmax()
    top = stats.loc[best]
    return (*chart_defaults(chart), f"{best[0]} × {best[1]} 的购买成功占比最高，为 {top['mean']:.1%}（{int(top['size']):,} 条）。浅色接近当前总体 {reference:.1f}%，蓝色高于总体，琥珀色低于总体。")


def region_channels(frame):
    fields = ("Region", "ReferralSource", "PreferredDevice")
    prefixes = dict(zip(fields, ("地区", "渠道", "设备")))
    nodes = [
        {"name": f"{prefixes[field]} {value}", "value": int(count)}
        for field in fields for value, count in frame[field].value_counts().sort_index().items()
    ]
    links = []
    for left, right in zip(fields, fields[1:]):
        counts = frame.groupby([left, right], observed=True).size()
        links.extend({"source": f"{prefixes[left]} {a}", "target": f"{prefixes[right]} {b}", "value": int(count)}
                     for (a, b), count in counts.items())
    chart = Sankey().add("记录数", nodes, links, node_gap=15, node_width=11,
                         linestyle_opt=opts.LineStyleOpts(opacity=0.32, curve=0.52, color="source"),
                         label_opts=opts.LabelOpts(color="#334d49"))
    chart.options["series"][0].update({"left": "3%", "right": "23%", "top": "6%", "bottom": "7%"})
    first_leg = max((link for link in links if link["source"].startswith("地区 ")), key=lambda row: row["value"])
    return (*chart_defaults(chart, 390), f"{first_leg['source']}和{first_leg['target']}的组合有 {first_leg['value']:,} 条记录，为地区与渠道组合中最多。线宽对应记录数量，连线表示相邻两列的组合分布。")


def recency_box(frame):
    names, points, counts = [], [], []
    for target, series in frame.groupby(TARGET, observed=True)["LastPurchaseDaysAgo"]:
        names.append("购买成功" if target else "未购买")
        points.append(series.quantile([0, 0.25, 0.5, 0.75, 1]).tolist())
        counts.append(len(series))
    chart = Boxplot().add_xaxis(names).add_yaxis("天数", points).set_global_opts(
        legend_opts=opts.LegendOpts(is_show=False), xaxis_opts=AXIS, yaxis_opts=AXIS,
        tooltip_opts=opts.TooltipOpts(trigger="item"),
    )
    readout = "，".join(f"{name}中位数 {row[2]:g} 天（{count:,} 条）" for name, row, count in zip(names, points, counts))
    return (*chart_defaults(chart), f"{readout}。箱体两端为第 25 和第 75 百分位，须线覆盖观察到的最小值与最大值。")


def channel_volume(frame):
    counts = frame["ReferralSource"].value_counts(ascending=True)
    chart = Bar().add_xaxis(counts.index.tolist()).add_yaxis(
        "记录数", counts.tolist(), category_gap="55%", label_opts=opts.LabelOpts(position="right"),
    ).reversal_axis().set_global_opts(legend_opts=opts.LegendOpts(is_show=False), tooltip_opts=opts.TooltipOpts(trigger="axis"))
    chart.options["grid"] = {"left": 98, "right": 76, "top": 22, "bottom": 36}
    chart.options["series"][0]["barMaxWidth"] = 17
    return (*chart_defaults(chart), f"{counts.index[-1]} 提供 {counts.iloc[-1]:,} 条记录，占当前范围的 {counts.iloc[-1] / len(frame):.1%}。比较渠道表现时，建议对照样本量和设备构成。")


CHARTS = {
    "客户年限与累计购买": (tenure_curve, "折线"),
    "客户层级购买结果": (segment_rates, "柱形"),
    "常购品类构成": (category_mix, "环形"),
    "来源渠道与设备": (channel_device, "热力"),
    "地区、渠道与设备": (region_channels, "桑基"),
    "最近购买间隔分布": (recency_box, "箱线"),
    "渠道样本量": (channel_volume, "条形"),
}
