"""Headerless-ingestion regressions use synthetic flowers, not absent source data."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd


class IrisIngestionTests(unittest.TestCase):
    def test_dml06_first_observation_is_data_not_a_header(self):
        notebook = json.loads(Path("Iris Notebook").read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory:
            source = Path(directory) / "iris.data"
            source.write_text(("5.1,3.5,1.4,0.2,Iris-setosa\n"
                               "6.0,2.2,4.0,1.0,Iris-versicolor\n"
                               "6.5,3.0,5.5,2.0,Iris-virginica\n") * 50)
            reader = SimpleNamespace(read_csv=lambda *args, **kwargs: pd.read_csv(source, **kwargs))
            namespace = {"pd": reader}
            with patch.dict(os.environ, {"IRIS_DATA_PATH": str(source)}):
                exec("".join(notebook["cells"][5]["source"]), namespace)
            self.assertEqual(len(namespace["df"]), 150)
            self.assertEqual(namespace["df"].iloc[0].tolist(), [5.1, 3.5, 1.4, 0.2, "Iris-setosa"])

    def test_wrong_row_count_is_rejected(self):
        from iris_data import load_iris
        with TemporaryDirectory() as directory:
            source = Path(directory) / "iris.data"
            source.write_text("5.1,3.5,1.4,0.2,Iris-setosa\n")
            with self.assertRaisesRegex(ValueError, "150"):
                load_iris(source)

    def test_schema_measurements_and_species_are_validated(self):
        from iris_data import load_iris
        cases = [("5.1,3.5,Iris-setosa\n", "five columns"),
                 ("5.1,3.5,1.4,0.2,Iris-setosa,extra\n", "five columns"),
                 ("oops,3.5,1.4,0.2,Iris-setosa\n", "measurements"),
                 ("inf,3.5,1.4,0.2,Iris-setosa\n", "finite"),
                 ("0,3.5,1.4,0.2,Iris-setosa\n", "positive"),
                 ("5.1,3.5,1.4,0.2,unidentified\n", "species"),
                 ("", "empty")]
        with TemporaryDirectory() as directory:
            source = Path(directory) / "iris.data"
            for text, error in cases:
                with self.subTest(text=text):
                    source.write_text(text)
                    with self.assertRaisesRegex(ValueError, error):
                        load_iris(source, expected_rows=None)
