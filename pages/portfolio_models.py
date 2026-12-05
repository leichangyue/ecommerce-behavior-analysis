"""Feature evidence, final evaluation, and model attribution."""

import hashlib
import logging

import pandas as pd
import streamlit as st
from pyecharts import options as opts
from pyecharts.charts import Bar, Line

from notebook.portfolio_charts import chart_defaults
from sklearn.model_selection import train_test_split

from notebook.project_data import LABELS, SOURCE, TARGET
from utils.portfolio_model import active_run, native_explanation, read_bundle, read_evaluation
from utils.portfolio_shap import render_native
from utils.portfolio_ui import chart_frame, evidence, heading, panel_heading, snapshot

MODEL_LABELS = {
    "Logistic Regression": "逻辑回归", "Decision Tree": "决策树",
    "Random Forest": "随机森林", "XGBoost": "XGBoost",
}
GROUP_LABELS = {
    "history": "购买历史", "engagement": "访问参与度",
    "loyalty": "忠诚与优惠", "channel": "渠道 × 设备",
}
LOG = logging.getLogger(__name__)


def current_evaluation():
    try:
        run_id = active_run()
        if run_id:
            return read_evaluation(run_id)
    except (OSError, ValueError, KeyError):
        LOG.exception("Could not read the published evaluation")
        st.error("当前实验报告无法读取，请核对模型产物或重新训练。")
        return None
    st.info("还没有可用的实验报告。请在项目目录运行 `python -m notebook.train_models`。")
    return None


def group_name(groups):
    return " + ".join(GROUP_LABELS[item] for item in groups) if groups else "原始字段"


def feature_lab():
    heading("特征工程", "在同一组验证折上比较原始字段和候选特征，保留有证据的组合。")
    result = current_evaluation()
    if result is None:
        return
    name = st.selectbox("比较算法", tuple(MODEL_LABELS), format_func=MODEL_LABELS.get, width=240)
    items = [row for row in result["feature_comparison"] if row["model"] == name]
    baseline = next(row["mean_auc"] for row in items if not row["groups"])
    selected = next(row for row in result["models"] if row["model"] == name)
    st.subheader("原始字段与候选组的对照")
    rows = []
    for item in items:
        row = {"特征配置": group_name(item["groups"]), "验证 AUC": item["mean_auc"], "较原始字段": item["mean_auc"] - baseline}
        row.update({f"第 {idx} 折": auc for idx, auc in enumerate(item["fold_auc"], 1)})
        rows.append(row)
    best = max(rows, key=lambda row: row["验证 AUC"])
    evidence("候选组的实际增益", f"验证 AUC 最高的是「{best['特征配置']}」，相对原始字段变化 {best['较原始字段']:+.5f}。进入调参的是「{group_name(selected['groups'])}」。")
    chart, details = st.columns([1.45, 1], border=True, gap="medium")
    with chart:
        panel_heading("候选组的 AUC 变化", "以原始字段为基准，虚线标出平均增益门槛")
        labels = ["全部候选组" if len(item["groups"]) > 1 else group_name(item["groups"]) for item in items]
        changes = [round(row["较原始字段"], 6) for row in rows]
        bars = Bar().add_xaxis(labels).add_yaxis(
            "AUC 差值", changes, label_opts=opts.LabelOpts(is_show=False),
            markline_opts=opts.MarkLineOpts(data=[opts.MarkLineItem(y=0.0005)], is_silent=True,
                                           label_opts=opts.LabelOpts(is_show=False)),
        ).set_global_opts(legend_opts=opts.LegendOpts(is_show=False),
                          tooltip_opts=opts.TooltipOpts(trigger="axis"),
                          xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=18)))
        bars.options["series"][0]["barMaxWidth"] = 28
        chart_frame(*chart_defaults(bars, 275), "各候选组的验证 AUC 差值")
    with details:
        panel_heading("跨折表现", "用相同验证折检查最佳候选的提升是否一致")
        winner = max(items, key=lambda item: item["mean_auc"])
        original = next(item for item in items if not item["groups"])
        gains = [new - old for new, old in zip(winner["fold_auc"], original["fold_auc"])]
        st.metric("最佳配置高于原始字段的折数", f"{sum(g > 0 for g in gains)} / {len(gains)}")
        st.caption(f"各折差值范围 {min(gains):+.5f} 至 {max(gains):+.5f}。图中虚线为平均增益门槛 0.0005。")
        st.write(f"进入调参的配置为 **{group_name(selected['groups'])}**。")
    with st.container(border=True):
        fold_tab, rules_tab = st.tabs(["验证折分数", "候选组与处理规则"])
        with fold_tab:
            st.caption(f"当前模型使用 {len(original['fold_auc'])} 个验证折。AUC 差值为候选配置减去同折的原始字段配置再取平均。")
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                         column_config={col: st.column_config.NumberColumn(format="%.5f") for col in rows[0] if col != "特征配置"})
        with rules_tab:
            st.dataframe(pd.DataFrame([
                ("购买历史", "历史年均购买次数、最近购买间隔对数"),
                ("访问参与度", "会话次数对数、停留时长对数"),
                ("忠诚与优惠", "是否使用优惠，以及它和满意度分别与会员身份的交互"),
                ("渠道 × 设备", "来源渠道和常用设备的组合类别"),
            ], columns=["候选组", "派生字段"]), hide_index=True, width="stretch")
            st.caption("每折独立拟合独热编码器，逻辑回归的标准化也在折内完成。")
    ablations = [row for row in result.get("ablations", []) if row["model"] == name]
    if ablations:
        st.subheader("逐组移除对照")
        st.dataframe(pd.DataFrame([{"移除特征组": GROUP_LABELS[row["removed_group"]], "AUC 变化": row["delta_auc"]}
                                   for row in ablations]), hide_index=True, width="stretch",
                     column_config={"AUC 变化": st.column_config.NumberColumn(format="%.5f")})


def model_review():
    heading("模型评测", "用训练集内部验证选择模型，隔离测试集用于衡量选定配置的表现。")
    result = current_evaluation()
    if result is None:
        return
    selected = next(row for row in result["models"] if row["model"] == result["winner"])
    a, b, c = st.columns(3)
    a.metric("验证集选定模型", MODEL_LABELS[selected["model"]])
    b.metric("最终测试 ROC-AUC", f"{selected['test']['roc_auc']:.4f}")
    c.metric("隔离测试记录", f"{result['test_rows']:,}")
    comparison = pd.DataFrame([
        {"算法": MODEL_LABELS[row["model"]], "验证 AUC": row["cv_auc"], "测试 AUC": row["test"]["roc_auc"],
         "测试 AP": row["test"]["average_precision"], "准确率": row["test"]["accuracy"],
         "精确率": row["test"]["precision"], "召回率": row["test"]["recall"], "F1": row["test"]["f1"]}
        for row in result["models"]
    ])
    st.caption(f"Optuna 和特征筛选在训练部分的 {result['cv_rows']:,} 条分层样本上做 {result['folds']} 折验证；最终配置在 {result['train_rows']:,} 条完整训练集上拟合。")
    ranked = sorted(result["models"], key=lambda row: row["cv_auc"], reverse=True)
    evidence("为什么选这个模型", f"{MODEL_LABELS[ranked[0]['model']]} 的内部验证 AUC 为 {ranked[0]['cv_auc']:.5f}，比 {MODEL_LABELS[ranked[1]['model']]} 高 {ranked[0]['cv_auc'] - ranked[1]['cv_auc']:.5f}。两者接近，测试指标用于报告。")
    roc = Line().add_xaxis([])
    for row in result["models"]:
        roc.add_yaxis(MODEL_LABELS[row["model"]], row["test"]["roc"], is_symbol_show=False,
                      label_opts=opts.LabelOpts(is_show=False), linestyle_opts=opts.LineStyleOpts(width=2.5))
    for series, row in zip(roc.options["series"], result["models"]):
        series["data"] = row["test"]["roc"]
    roc.set_global_opts(xaxis_opts=opts.AxisOpts(type_="value", min_=0, max_=1, name="假正率"),
                        yaxis_opts=opts.AxisOpts(type_="value", min_=0, max_=1, name="真正率"),
                        tooltip_opts=opts.TooltipOpts(trigger="item"))
    names = list(MODEL_LABELS)
    name = st.selectbox("查看模型明细", names, index=names.index(result["winner"]), format_func=MODEL_LABELS.get, width=245)
    model = next(row for row in result["models"] if row["model"] == name)
    a, b = st.columns((1.45, 1), gap="medium", border=True)
    with a:
        panel_heading("四种算法的测试 ROC", "使用同一批隔离测试记录，比较识别与误报的取舍")
        chart_frame(*chart_defaults(roc, 300), "四种算法 ROC 曲线")
    with b:
        panel_heading("预测结果分布", "随上方模型切换，区分命中、误判和漏判")
        (tn, fp), (fn, tp) = model["test"]["confusion"]
        cells = [("正确识别未购买", tn, False), ("误判为购买", fp, True),
                 ("漏判购买", fn, True), ("正确识别购买", tp, False)]
        st.html('<div class="commerce-matrix">' + "".join(
            f'<div class="commerce-matrix-cell{" is-error" if error else ""}"><b>{count:,}</b>{label}</div>'
            for label, count, error in cells) + "</div>")
        st.caption(f"真实未购买记录中 {fp / (tn + fp):.1%} 被误判；真实购买记录中 {fn / (fn + tp):.1%} 被漏判。")
    with st.container(border=True):
        results_tab, trials_tab, registry_tab = st.tabs(["四算法指标", "调参记录", "模型版本"])
        with results_tab:
            st.dataframe(comparison, width="stretch", hide_index=True,
                         column_config={name: st.column_config.NumberColumn(format="%.4f") for name in comparison if name != "算法"})
            st.download_button("下载本次指标 CSV", comparison.to_csv(index=False).encode("utf-8-sig"), "模型评测.csv", "text/csv")
        with trials_tab:
            st.caption(f"{MODEL_LABELS[name]} · Optuna 的参数和验证 AUC，可用于复盘参数选择。")
            st.dataframe(pd.DataFrame([{"试验": trial["trial"] + 1, "验证 AUC": trial["auc"],
                                        "超参数": " / ".join(f"{key}={value:.5g}" for key, value in trial["params"].items())}
                                       for trial in result["trials"][name]]), hide_index=True, width="stretch")
        with registry_tab:
            st.write(f"MLflow 注册模型为 CustomerPurchaseSnapshot v{result['registry_version']}。通过运行 ID 可以找到本次报告使用的模型。")
            st.code(result["run_id"], language=None)
            if result.get("source_sha256"):
                st.caption(f"原始文件 SHA-256：{result['source_sha256']}")
            st.code('python -m mlflow ui --backend-store-uri sqlite:///notebook/result/portfolio/tracking.sqlite --port 5000', language="powershell")


@st.cache_data(show_spinner=False)
def global_explanation(run_id, source_mtime):
    bundle = read_bundle(run_id)
    report = read_evaluation(run_id)
    with SOURCE.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != report["source_sha256"]:
            raise ValueError("原始数据与当前注册模型不匹配。")
    data, _ = snapshot()
    training, _, _, _ = train_test_split(data, data[TARGET], test_size=0.2,
                                          stratify=data[TARGET], random_state=report["seed"])
    pool = training.drop(index=bundle["background"].index)
    sample, _ = train_test_split(pool, train_size=600, stratify=pool[TARGET], random_state=report["seed"])
    return native_explanation(run_id, sample.drop(columns=TARGET))


def explanations():
    import shap

    heading("模型解释", "查看选定模型在训练样本上的主要特征贡献，并理解解释的范围。")
    result = current_evaluation()
    if result is None:
        return
    try:
        with st.spinner("正在计算 SHAP"):
            explained = global_explanation(result["run_id"], SOURCE.stat().st_mtime_ns)
        mode_area, feature_area = st.columns(2, gap="medium")
        view = mode_area.radio("解释视图", ["贡献分布", "特征依赖", "重要性排名"], horizontal=True)
        if view == "特征依赖":
            options = [LABELS[col] for col in ("Age", "AnnualIncome", "CustomerTenureYears",
                                               "LastPurchaseDaysAgo", "TimeSpentOnWebsite")]
            title = feature_area.selectbox("连续特征", options, width=260)
        graph, reading = st.columns(2, gap="medium", border=True)
        with graph:
            panel_heading(view, "原生 SHAP · 从训练集按比例抽取 600 条记录")
            if view == "贡献分布":
                render_native(shap.plots.beeswarm, explained, max_display=10, canvas=(8, 4.6), plot_size=(8, 4.6))
            elif view == "特征依赖":
                render_native(shap.plots.scatter, explained[:, title], dot_size=12, alpha=0.55, canvas=(8, 4.6))
            else:
                render_native(shap.plots.bar, explained, max_display=10, canvas=(8, 4.6))
            st.caption("每种视图使用同一批 600 条记录。贡献值表示模型输出的变化。")
    except Exception:
        LOG.exception("SHAP summary could not be calculated")
        st.warning("当前模型的 SHAP 解释不可用。请检查模型产物和 SHAP 版本。")
        return
    with reading:
        panel_heading("图表怎么读", "结合当前视图的实际结果和坐标含义")
        if view == "特征依赖":
            values = explained[:, title].values
            evidence(f"{title}的贡献方向", f"{(values > 0).sum()} 条记录的贡献为正，{(values < 0).sum()} 条为负，{(values == 0).sum()} 条为零。")
            feature = explained[:, title].data
            lower, upper = pd.Series(feature).quantile([0.25, 0.75])
            if lower < upper:
                low_mean = values[feature <= lower].mean()
                high_mean = values[feature >= upper].mean()
                evidence("低值组与高值组", f"取值 ≤ {lower:,.2f} 时平均贡献为 {low_mean:+.2f}；取值 ≥ {upper:,.2f} 时为 {high_mean:+.2f}。分组界线来自当前样本的上下四分位。")
        else:
            scores = abs(explained.values).mean(axis=0)
            index = scores.argmax()
            lead = explained.feature_names[index]
            evidence("这次分析的主要特征", f"「{lead}」的平均绝对贡献最大，为 {scores[index]:.2f}。")
            other = scores.argsort()[-2]
            evidence("对照特征", f"排名第二的是「{explained.feature_names[other]}」，平均绝对贡献 {scores[other]:.2f}。两项按贡献大小排序，方向可以在贡献分布中比较。")
        with st.popover("读图与样本", icon=":material/info:"):
            notes = {
                "贡献分布": "每个点代表一条记录。横轴左右表示降低或提高模型输出，颜色代表该记录的特征取值高低。",
                "特征依赖": "横轴表示当前特征的取值，纵轴表示它对模型输出的贡献。同一取值的点分散时，贡献随其他输入共同变化。",
                "重要性排名": "长度为样本上的平均绝对 SHAP 值。条越长，特征对模型输出的平均影响幅度越大。",
            }
            st.write(notes[view])
            st.caption("按购买状态比例从训练集中抽取 600 条记录，排除背景样本。贡献是模型关联。")
