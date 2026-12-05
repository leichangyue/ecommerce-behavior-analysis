"""Regression checks for the published pipeline and seven Streamlit views."""

import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from notebook.project_data import FEATURES, SOURCE
from utils.portfolio_model import active_run, explain_rows, predict_rows, read_bundle


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_id = active_run()
        if cls.run_id is None:
            raise unittest.SkipTest("Run notebook.train_models before checking published predictions.")
        cls.pipe = read_bundle(cls.run_id)["pipeline"]
        cls.rows = pd.read_csv(SOURCE, nrows=3).loc[:, list(FEATURES)]

    def test_same_record_has_same_probability_in_a_batch(self):
        single, _ = predict_rows(self.pipe, self.rows.iloc[[0]])
        batch, _ = predict_rows(self.pipe, self.rows)
        self.assertAlmostEqual(single.at[0, "购买概率"], batch.at[0, "购买概率"], places=12)

    def test_invalid_row_keeps_its_identity_and_has_no_probability(self):
        rows = self.rows.copy()
        rows.loc[1, "Age"] = -2
        result, valid = predict_rows(self.pipe, rows)
        self.assertEqual(result.loc[1, "记录"], 2)
        self.assertEqual(result.loc[1, "问题字段"], "年龄")
        self.assertTrue(pd.isna(result.loc[1, "购买概率"]))
        self.assertNotIn(1, valid.index)

    def test_shap_is_finite_and_matches_the_model_feature_count(self):
        _, valid = predict_rows(self.pipe, self.rows.iloc[[0]])
        values, base = explain_rows(self.run_id, valid)
        self.assertEqual(values.shape, (1, self.pipe.named_steps["model"].n_features_in_))
        self.assertTrue(np.isfinite(values.to_numpy()).all())
        self.assertTrue(np.isfinite(base).all())


class PageTests(unittest.TestCase):
    def test_all_pages_render(self):
        pages = (
            ("portfolio_data", "overview"), ("portfolio_data", "data_quality"),
            ("portfolio_data", "insights"), ("portfolio_models", "feature_lab"),
            ("portfolio_models", "model_review"), ("portfolio_models", "explanations"),
            ("portfolio_prediction", "prediction"),
        )
        for module, page in pages:
            with self.subTest(page=page):
                source = f"from pages.{module} import {page}\n{page}()"
                app = AppTest.from_string(source).run(timeout=75)
                self.assertFalse(app.exception)
                self.assertFalse(app.error)

    def test_filter_changes_the_sample_count(self):
        app = AppTest.from_string("from pages.portfolio_data import insights\ninsights()").run(timeout=75)
        total = app.metric[0].value
        app.multiselect(key="insight_Region").set_value(["East"]).run(timeout=45)
        self.assertNotEqual(app.metric[0].value, total)
        self.assertFalse(app.exception)

    def test_single_prediction_displays_a_probability(self):
        if active_run() is None:
            self.skipTest("Run notebook.train_models to test the prediction page.")
        app = AppTest.from_string("from pages.portfolio_prediction import prediction\nprediction()").run(timeout=75)
        app.button[0].click().run(timeout=45)
        self.assertFalse(app.exception)
        self.assertFalse(app.warning)
        self.assertEqual(app.metric[0].label, "模型输出的购买概率")
        self.assertEqual(app.metric[2].label, "使用优惠次数")
        self.assertTrue(app.get("imgs"))

    def test_all_native_explanation_views_render(self):
        if active_run() is None:
            self.skipTest("Run notebook.train_models to test explanations.")
        app = AppTest.from_string("from pages.portfolio_models import explanations\nexplanations()").run(timeout=75)
        for view in ("贡献分布", "特征依赖", "重要性排名"):
            app.radio[0].set_value(view).run(timeout=45)
            self.assertFalse(app.exception)
            self.assertFalse(app.warning)
            self.assertTrue(app.get("imgs"))
