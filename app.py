"""Streamlit entry point for the customer analytics workbench."""

import streamlit as st

from notebook.project_data import ROOT
from pages.portfolio_data import data_quality, insights, overview
from pages.portfolio_models import explanations, feature_lab, model_review
from pages.portfolio_prediction import prediction

st.set_page_config(page_title="电商用户行为分析", page_icon=":material/analytics:", layout="wide")
st.html(ROOT / "styles" / "portfolio.css")

pages = st.navigation({
    "数据分析": [
        st.Page(overview, title="总览", icon=":material/space_dashboard:", default=True),
        st.Page(data_quality, title="数据质量", icon=":material/fact_check:", url_path="quality"),
        st.Page(insights, title="行为洞察", icon=":material/monitoring:", url_path="insights"),
    ],
    "模型实验": [
        st.Page(feature_lab, title="特征工程", icon=":material/tune:", url_path="features"),
        st.Page(model_review, title="模型评测", icon=":material/stacked_line_chart:", url_path="evaluation"),
        st.Page(explanations, title="模型解释", icon=":material/account_tree:", url_path="explain"),
    ],
    "模型应用": [
        st.Page(prediction, title="购买预测", icon=":material/online_prediction:", url_path="predict"),
    ],
})
with st.sidebar:
    st.divider()
    st.caption("客户购买行为数据集 · 快照分析")
pages.run()
