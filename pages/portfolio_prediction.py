"""Single-record and uploaded-file prediction using the same published pipeline."""

import hashlib
import html
import logging
from io import BytesIO
from zipfile import BadZipFile

import pandas as pd
import streamlit as st
from openpyxl.utils.exceptions import InvalidFileException

from notebook.project_data import CATEGORICAL, FEATURES, INTEGER, LABELS, RANGES
from pages.portfolio_models import MODEL_LABELS, current_evaluation
from utils.portfolio_model import native_explanation, predict_rows, read_bundle
from utils.portfolio_shap import render_native
from utils.portfolio_ui import heading, panel_heading, snapshot

LOG = logging.getLogger(__name__)
MAX_BATCH_ROWS = 50_000
CUSTOMER_NUMBERS = ("Age", "AnnualIncome", "CustomerTenureYears", "TimeSpentOnWebsite", "SessionCount", "CustomerSatisfaction")
PURCHASE_NUMBERS = ("NumberOfPurchases", "LastPurchaseDaysAgo", "DiscountsAvailed", "LoyaltyProgram")


def show_result(result, valid):
    if valid.empty:
        st.warning(f"请检查这些字段：{result.iloc[0]['问题字段']}。")
        return
    prediction = result.iloc[0]
    record = valid.iloc[0]
    left, right = st.columns(2, border=True)
    left.metric("模型输出的购买概率", f"{prediction['购买概率']:.1%}")
    right.metric("预测类别", prediction["预测类别"])
    left, right = st.columns(2, border=True)
    left.metric("使用优惠次数", f"{record['DiscountsAvailed']:g} 次")
    right.metric("忠诚计划", "已参与" if record["LoyaltyProgram"] else "未参与")
    st.caption(f"本次输入距离最近购买 {record['LastPurchaseDaysAgo']:g} 天，记录了 {record['SessionCount']:g} 次会话。"
               "此概率来自当前快照的模型输出。")


def show_record_context(record):
    st.markdown("**预填样本的关键输入**")
    facts = (
        ("最近购买间隔", f"{record['LastPurchaseDaysAgo']:g} 天"),
        ("会话次数", f"{record['SessionCount']:g} 次"),
        ("使用优惠", f"{record['DiscountsAvailed']:g} 次"),
        ("忠诚计划", "已参与" if record["LoyaltyProgram"] else "未参与"),
    )
    st.html('<div class="commerce-panel-facts">' + "".join(
        f"<div>{label}<strong>{value}</strong></div>" for label, value in facts) + "</div>")


def show_explanation(run_id, valid):
    import shap

    try:
        explanation = native_explanation(run_id, valid)[0]
        graph, reading = st.columns(2, gap="medium", border=True)
        with graph:
            panel_heading("单条预测解释", "原生 SHAP 瀑布图 · 从基准值到本次输出")
            render_native(shap.plots.waterfall, explanation, max_display=8)
            st.caption("从底部基准值开始阅读。箭头向右表示提高模型输出，向左表示降低。")
        with reading:
            panel_heading("哪些特征改变了结果", "按绝对贡献列出影响最大的字段")
            ranked = sorted(zip(explanation.feature_names, explanation.values), key=lambda item: abs(item[1]), reverse=True)
            cards = []
            for name, value in ranked[:4]:
                direction = "推高" if value > 0 else "压低" if value < 0 else "未改变"
                tone = "positive" if value > 0 else "negative" if value < 0 else "neutral"
                cards.append(f'<article class="commerce-driver {tone}"><strong>{value:+.2f}</strong>'
                             f'<span>{html.escape(name)}</span><small>{direction}模型输出</small></article>')
            st.html('<div class="commerce-driver-grid">' + "".join(cards) + "</div>")
            baseline = float(explanation.base_values)
            output = baseline + float(explanation.values.sum())
            scale = {"XGBoost": "log-odds", "Logistic Regression": "log-odds"}.get(read_bundle(run_id)["model"], "概率")
            st.caption(f"从基准值 {baseline:.2f} 到本次输出 {output:.2f}（{scale}）。上方仅列出绝对贡献最大的四项。")
            with st.popover("基准值说明", icon=":material/info:"):
                st.write(f"将每项贡献加到 {baseline:.2f}，得到输出 {output:.2f}（{scale}）。图中向右的箭头提高输出，向左的箭头降低输出。")
    except Exception:
        LOG.exception("SHAP explanation could not be calculated")
        st.warning("这条预测的 SHAP 解释当前不可用。")
        return


def numeric_fields(fields, defaults):
    areas = st.columns(2, gap="medium")
    values = {}
    for i, field in enumerate(fields):
        minimum, maximum = RANGES.get(field, (0, None))
        kind, step = (int, 1) if field in INTEGER else (float, 0.1)
        values[field] = areas[i % 2].number_input(
            LABELS[field], min_value=kind(minimum), max_value=maximum, value=kind(defaults[field]), step=step, key=field,
        )
    return values


def single_entry(run_id, pipeline, data):
    defaults = data.iloc[0]
    with st.form("customer_prediction", border=False):
        numeric_area, history_area, category_area = st.tabs(["客户与访问", "购买与优惠", "类别特征"])
        with numeric_area:
            record = numeric_fields(CUSTOMER_NUMBERS, defaults)
        with history_area:
            record.update(numeric_fields(PURCHASE_NUMBERS, defaults))
        with category_area:
            first, second = st.columns(2)
            for i, field in enumerate(CATEGORICAL):
                options = sorted(data[field].unique())
                area = first if i % 2 == 0 else second
                record[field] = area.selectbox(LABELS[field], options, index=options.index(defaults[field]), key=field)
        st.caption("三个标签页使用同一条预填样本，一次提交全部字段。")
        submitted = st.form_submit_button("预测购买状态", type="primary")
    if submitted:
        result, features = predict_rows(pipeline, pd.DataFrame([record]))
        st.session_state["single_prediction"] = (run_id, result, features)
    saved = st.session_state.get("single_prediction")
    return saved[1:] if saved and saved[0] == run_id else None


def read_upload(upload):
    content = upload.getvalue()
    if upload.name.lower().endswith(".xlsx"):
        frame = pd.read_excel(BytesIO(content), engine="openpyxl", nrows=MAX_BATCH_ROWS + 1)
    else:
        try:
            frame = pd.read_csv(BytesIO(content), encoding="utf-8-sig", nrows=MAX_BATCH_ROWS + 1)
        except UnicodeDecodeError:
            frame = pd.read_csv(BytesIO(content), encoding="gb18030", nrows=MAX_BATCH_ROWS + 1)
    if frame.empty:
        raise ValueError("文件里没有数据行。")
    if len(frame) > MAX_BATCH_ROWS:
        raise ValueError(f"单次最多处理 {MAX_BATCH_ROWS:,} 条，请拆分文件。")
    return frame


def batch_entry(run_id, pipeline, data):
    template = data.loc[:, list(FEATURES)].head(3).to_csv(index=False).encode("utf-8-sig")
    with st.container(key="prediction_workspace"):
        files, overview = st.columns([1, 1.08], gap="medium", border=True)
        with files:
            panel_heading("导入记录", "上传 CSV 或 Excel，使用示例文件核对列名")
            upload = st.file_uploader("上传 CSV 或 Excel", type=["csv", "xlsx"],
                                     help=f"保留原始英文列名，最多 {MAX_BATCH_ROWS:,} 行。")
            left, right = st.columns(2)
            left.download_button("下载示例 CSV", template, "预测输入模板.csv", "text/csv")
            run = right.button("运行批量预测", type="primary", disabled=upload is None)
        with overview:
            panel_heading("批次结果", "处理状态和当前批次的记录数量")
            summary = st.empty()
    if upload is None:
        summary.info("上传表格后运行预测，结果按原文件顺序展示。")
        return
    file_identity = (run_id, upload.name, hashlib.sha256(upload.getvalue()).hexdigest())
    if run:
        st.session_state.pop("batch_prediction", None)
        try:
            frame = read_upload(upload)
            result, valid = predict_rows(pipeline, frame)
        except (ValueError, OSError, BadZipFile, InvalidFileException) as error:
            st.error(f"无法处理此文件。{error}")
        else:
            export = pd.concat([frame.add_prefix("输入_"), result], axis=1)
            st.session_state["batch_prediction"] = (file_identity, result, valid, export)
    saved = st.session_state.get("batch_prediction")
    if saved is None or saved[0] != file_identity:
        summary.info("文件已就绪，点击「运行批量预测」计算结果。")
        return
    _, result, valid, export = saved
    with summary.container():
        a, b = st.columns(2)
        a.metric("预测完成", f"{len(valid):,}")
        b.metric("需要检查", f"{len(result) - len(valid):,}")
    tools_area, _ = st.columns([1, 1.3])
    minimum = tools_area.slider("最低展示概率", 0, 100, 0, step=5,
                                help="只筛选展示和导出名单，预测类别仍来自模型原有判定规则。")
    matching = result["购买概率"].ge(minimum / 100)
    filtered = result.loc[matching | result["购买概率"].isna()]
    st.caption(f"显示 {len(filtered):,} / {len(result):,} 条记录，输入异常行始终可见。")
    st.dataframe(filtered, hide_index=True, width="stretch",
                 column_config={"购买概率": st.column_config.NumberColumn(format="percent")})
    st.download_button("下载完整预测结果 CSV", export.to_csv(index=False).encode("utf-8-sig"), "批量预测结果.csv", "text/csv")
    if minimum > 0 and matching.any():
        st.download_button("下载筛选名单 CSV", export.loc[matching].to_csv(index=False).encode("utf-8-sig"),
                           "筛选预测名单.csv", "text/csv")
    explainable = valid.index[valid.index.isin(filtered.index)]
    if len(explainable):
        selected = st.selectbox("解释一条已预测记录", explainable, format_func=lambda idx: f"记录 {idx + 1}", width=240)
        if st.button("计算此记录的 SHAP"):
            show_result(result.loc[[selected]], valid.loc[[selected]])
            show_explanation(run_id, valid.loc[[selected]])


def prediction():
    heading("购买预测", "输入客户特征，查看单条解释，或上传表格批量获得预测。")
    evaluation = current_evaluation()
    if evaluation is None:
        return
    run_id = evaluation["run_id"]
    try:
        bundle = read_bundle(run_id)
    except Exception:
        LOG.exception("Published model could not be loaded")
        st.error("当前模型无法加载，请检查训练产物与运行环境。")
        return
    st.caption(f"当前模型：{MODEL_LABELS[bundle['model']]}　·　注册版本 {evaluation['registry_version']}")
    data, _ = snapshot()
    mode = st.radio("预测方式", ["单条预测", "批量预测"], horizontal=True)
    if mode == "批量预测":
        batch_entry(run_id, bundle["pipeline"], data)
    else:
        with st.container(key="prediction_workspace"):
            inputs, results = st.columns(2, gap="medium", border=True)
            with inputs:
                panel_heading("客户输入", "数值与类别分开编辑，提交后同步更新右侧")
                saved = single_entry(run_id, bundle["pipeline"], data)
            with results:
                panel_heading("预测结果", "本次分类、购买概率与用于预测的输入")
                if saved:
                    show_result(*saved)
                else:
                    st.info("填写左侧表单后，点击「预测购买状态」查看结果。")
                    show_record_context(data.iloc[0])
        if saved and not saved[1].empty:
            show_explanation(run_id, saved[1])
