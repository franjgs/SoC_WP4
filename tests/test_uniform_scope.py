import unittest
from unittest.mock import patch

import pandas as pd

import src.encoding as encoding
import src.preprocessing as preprocessing


def _base_cfg(scope="global", enabled=True):
    """
    Build the minimal config needed by uniform scope tests.
    """
    return {
        "preprocessing": {
            "drop_titulo": [],
            "projects_drop": [],
            "uniform": {
                "enabled": enabled,
                "scope": scope,
                "mode": "dynamic",
                "weight_positive": 1,
            },
        },
        "features": {
            "binary": ["feature_a"],
            "numeric": [],
            "categorical": ["feature_b"],
            "nlp": [],
        },
    }


class UniformScopeTests(unittest.TestCase):
    def test_preprocess_applies_uniform_for_global_scope(self):
        """
        Global scope keeps legacy uniformization inside preprocess.
        """
        calls = {"uniform": 0}

        def fake_preprocessing(df_alarms, **kwargs):
            return df_alarms.copy()

        def fake_uniform(df, columns_uni, mode, weight_positive):
            calls["uniform"] += 1
            result = df.copy()
            result["Label0"] = True
            return result

        df = pd.DataFrame(
            {
                "feature_a": [1, 1],
                "feature_b": ["x", "x"],
                "Label0": [False, False],
            }
        )

        with patch.object(preprocessing, "func_preprocessing", fake_preprocessing):
            with patch.object(preprocessing, "func_uniform", fake_uniform):
                result = preprocessing.preprocess(df, _base_cfg(scope="global"))

        self.assertEqual(calls["uniform"], 1)
        self.assertEqual(result["Label0"].tolist(), [True, True])

    def test_preprocess_skips_uniform_for_train_only_scope(self):
        """
        Train-only scope postpones uniformization until after split creation.
        """
        calls = {"uniform": 0}

        def fake_preprocessing(df_alarms, **kwargs):
            return df_alarms.copy()

        def fake_uniform(df, columns_uni, mode, weight_positive):
            calls["uniform"] += 1
            return df

        df = pd.DataFrame(
            {
                "feature_a": [1, 1],
                "feature_b": ["x", "x"],
                "Label0": [False, True],
            }
        )

        with patch.object(preprocessing, "func_preprocessing", fake_preprocessing):
            with patch.object(preprocessing, "func_uniform", fake_uniform):
                result = preprocessing.preprocess(df, _base_cfg(scope="train_only"))

        self.assertEqual(calls["uniform"], 0)
        self.assertEqual(result["Label0"].tolist(), [False, True])

    def test_apply_uniform_to_split_train_only_changes_only_train_labels(self):
        """
        Train-only uniformization copies back Label* values only for train0 rows.
        """
        def fake_uniform(df, columns_uni, mode, weight_positive):
            result = df.copy()
            result["Label0"] = True
            result["Auxiliary"] = "created_by_uniform"
            return result

        df = pd.DataFrame(
            {
                "feature_a": [1, 1, 2, 2, 3, 3],
                "feature_b": ["x", "x", "y", "y", "z", "z"],
                "Label0": [False, False, False, True, False, True],
            }
        )
        original = df.copy()
        split_idx = {
            "train0": [0, 2],
            "val0": [1, 3],
            "test0": [4, 5],
        }

        with patch.object(preprocessing, "func_uniform", fake_uniform):
            result = preprocessing.apply_uniform_to_split_train_only(
                df,
                split_idx,
                _base_cfg(scope="train_only"),
            )

        self.assertEqual(result.index.tolist(), original.index.tolist())
        self.assertEqual(result["Label0"].tolist(), [True, False, True, True, False, True])
        self.assertEqual(
            result.loc[split_idx["val0"], "Label0"].tolist(),
            original.loc[split_idx["val0"], "Label0"].tolist(),
        )
        self.assertEqual(
            result.loc[split_idx["test0"], "Label0"].tolist(),
            original.loc[split_idx["test0"], "Label0"].tolist(),
        )
        self.assertNotIn("Auxiliary", result.columns)
        self.assertTrue(df.equals(original))

    def test_build_uniform_tag(self):
        """
        Encoding tags distinguish original, global-standardized and train-only labels.
        """
        cases = [
            (_base_cfg(enabled=False), "_label_orig"),
            (_base_cfg(scope="global"), "_label_std_global"),
            (_base_cfg(scope="train_only"), "_label_std_train_only"),
            ({"preprocessing": {"uniform": {"enabled": True}}}, "_label_std_global"),
        ]

        for cfg, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(encoding._build_uniform_tag(cfg), expected)


if __name__ == "__main__":
    unittest.main()
