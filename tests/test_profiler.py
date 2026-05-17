"""
Testes para src/profiler.py.

Valida coleta de métricas de performance, agregação por fase
e exportação de DataFrames de profiling.
"""

import os

import pytest

from src.profiler import Profiler


class TestRecordArticle:

    def test_dataframe_empty_on_init(self):
        p = Profiler()
        df = p.dataframe
        assert len(df) == 0
        expected_cols = [
            "article_id", "phase", "timestamp", "elapsed_ms",
            "tokens_before", "tokens_after",
        ]
        assert list(df.columns) == expected_cols

    def test_record_article_adds_row(self):
        p = Profiler()
        p.record_article("norm", 1, 0, 98, elapsed_ms=0.45)
        assert len(p.dataframe) == 1

    def test_record_article_correct_fields(self):
        p = Profiler()
        p.record_article("baseline", 5, 100, 95, elapsed_ms=1.5)
        row = p.dataframe.iloc[0]
        assert row["article_id"] == 5
        assert row["phase"] == "baseline"
        assert row["tokens_before"] == 100
        assert row["tokens_after"] == 95
        assert row["elapsed_ms"] == 1.5

    def test_multiple_articles_across_phases(self):
        p = Profiler()
        p.record_article("norm", 1, 0, 10, 0.1)
        p.record_article("norm", 2, 0, 20, 0.2)
        p.record_article("baseline", 1, 10, 10, 0.05)
        p.record_article("baseline", 2, 20, 20, 0.08)
        assert len(p.dataframe) == 4


class TestPhaseSummary:

    def test_phase_summary_has_one_row_per_phase(self):
        p = Profiler()
        p.record_article("norm", 1, 0, 10, 1.0)
        p.record_article("baseline", 1, 10, 10, 0.5)
        summary = p.phase_summary()
        assert len(summary) == 2

    def test_phase_summary_total_ms_matches_sum(self):
        p = Profiler()
        p.record_article("norm", 1, 0, 10, 1.5)
        p.record_article("norm", 2, 0, 20, 2.5)
        summary = p.phase_summary()
        assert summary[summary["phase"] == "norm"]["total_ms"].iloc[0] == 4.0

    def test_phase_summary_num_articles(self):
        p = Profiler()
        for i in range(1, 6):
            p.record_article("stem", i, 10, 8, 0.1)
        summary = p.phase_summary()
        assert summary[summary["phase"] == "stem"]["num_articles"].iloc[0] == 5


class TestSlowestArticles:

    def test_slowest_articles_returns_n_rows(self):
        p = Profiler()
        for i in range(1, 6):
            p.record_article("norm", i, 0, 10, elapsed_ms=float(i))
        result = p.slowest_articles("norm", n=3)
        assert len(result) == 3
        assert result["elapsed_ms"].iloc[0] >= result["elapsed_ms"].iloc[2]

    def test_slowest_articles_empty_phase(self):
        p = Profiler()
        result = p.slowest_articles("no_data", n=5)
        assert len(result) == 0


class TestTokensPerSecond:

    def test_tokens_per_second_positive(self):
        p = Profiler()
        p.record_article("norm", 1, 0, 100, elapsed_ms=1000.0)
        assert p.tokens_per_second("norm") == 100.0

    def test_tokens_per_second_empty_returns_zero(self):
        p = Profiler()
        assert p.tokens_per_second("nonexistent") == 0.0


class TestExport:

    def test_export_creates_files(self, tmp_path):
        p = Profiler()
        p.record_article("norm", 1, 0, 10, 1.0)
        data_path = str(tmp_path / "profiling_data.csv")
        summary_path = str(tmp_path / "profiling_summary.csv")
        p.export(data_path, summary_path)
        assert os.path.exists(data_path)
        assert os.path.exists(summary_path)

    def test_export_empty_profiler(self, tmp_path):
        p = Profiler()
        data_path = str(tmp_path / "empty_data.csv")
        summary_path = str(tmp_path / "empty_summary.csv")
        p.export(data_path, summary_path)
        assert os.path.exists(data_path)
        assert os.path.exists(summary_path)
