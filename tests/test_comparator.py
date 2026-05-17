"""
Testes para src/comparator.py.

Valida construção do DataFrame de comparação entre fluxos,
métricas de concordância e exportação CSV.
"""

import os

import pandas as pd
import pytest

from src.comparator import FlowComparator


class TestBuild:

    def test_build_creates_dataframe(self):
        fc = FlowComparator()
        df = fc.build({"baseline": [["a", "b"]], "stem": [["a", "c"]]})
        assert isinstance(df, pd.DataFrame)
        assert not df.empty

    def test_build_correct_columns(self):
        fc = FlowComparator()
        df = fc.build({"baseline": [["x"]], "stem": [["y"]]})
        expected_cols = {"article_id", "original_position", "baseline", "stem"}
        assert set(df.columns) == expected_cols

    def test_build_correct_row_count(self):
        fc = FlowComparator()
        flow_outputs = {
            "baseline": [["a", "b"], ["c"]],
            "stem": [["a", "b_s"], ["c_s"]],
        }
        df = fc.build(flow_outputs)
        assert len(df) == 3  # 2 from first article + 1 from second

    def test_build_with_titles(self):
        fc = FlowComparator()
        df = fc.build(
            {"baseline": [["x"]], "stem": [["y"]]},
            article_titles=["Artigo 1"],
        )
        assert "title" in df.columns
        assert df["title"].iloc[0] == "Artigo 1"

    def test_build_empty_raises_valueerror(self):
        fc = FlowComparator()
        with pytest.raises(ValueError, match="flow_outputs não pode ser vazio"):
            fc.build({})

    def test_build_mismatched_article_counts_raises(self):
        fc = FlowComparator()
        with pytest.raises(ValueError, match="número diferente de artigos"):
            fc.build({"baseline": [["a"]], "stem": [["a"], ["b"]]})


class TestAgreementRate:

    def test_agreement_rate_identical_returns_1(self):
        fc = FlowComparator()
        fc.build({"baseline": [["a", "b"]], "stem": [["a", "b"]]})
        assert fc.agreement_rate("baseline", "stem") == 1.0

    def test_agreement_rate_different_returns_less_than_1(self):
        fc = FlowComparator()
        fc.build({"baseline": [["a", "b"]], "stem": [["a", "c"]]})
        assert fc.agreement_rate("baseline", "stem") < 1.0
        assert fc.agreement_rate("baseline", "stem") == 0.5

    def test_agreement_rate_before_build_raises(self):
        fc = FlowComparator()
        with pytest.raises(RuntimeError, match="build"):
            fc.agreement_rate("a", "b")


class TestTokenChangeCounts:

    def test_token_change_counts_sum_equals_total(self):
        fc = FlowComparator()
        fc.build({"baseline": [["a", "b", "c"]], "stem": [["a", "b_s", "c"]]})
        changes = fc.token_change_counts("stem")
        assert changes["count"].sum() == 3

    def test_token_change_counts_pct_sums_to_100(self):
        fc = FlowComparator()
        fc.build({"baseline": [["a", "b"]], "stem": [["a", "c"]]})
        changes = fc.token_change_counts("stem")
        assert abs(changes["pct"].sum() - 100.0) < 0.1


class TestExport:

    def test_export_creates_csv(self, tmp_path):
        fc = FlowComparator()
        fc.build({"baseline": [["a"]], "stem": [["b"]]})
        out = str(tmp_path / "comparison.csv")
        fc.export(out)
        assert os.path.exists(out)
        df = pd.read_csv(out)
        assert not df.empty

    def test_export_before_build_raises(self, tmp_path):
        fc = FlowComparator()
        with pytest.raises(RuntimeError, match="build"):
            fc.export(str(tmp_path / "nope.csv"))
