"""
Testes para src/dataframe_exporter.py.

Valida exportação de DataFrames de fluxos, comparação entre
fluxos e resumo de vocabulário via DataFrameExporter.
"""

import pytest

from src.dataframe_exporter import DataFrameExporter
from src.parser import Article


@pytest.fixture
def sample_articles():
    return [
        Article(title="Artigo 1", url="https://ex.com/1", content="..."),
        Article(title="Artigo 2", url="https://ex.com/2", content="..."),
    ]


@pytest.fixture
def sample_flow_outputs():
    return {
        "baseline": [["processamento", "linguagem"], ["computador"]],
        "stemming": [["process", "ling"], ["comput"]],
    }


@pytest.fixture
def exporter(sample_articles, sample_flow_outputs):
    return DataFrameExporter(sample_articles, sample_flow_outputs)


class TestToDataFrame:

    def test_to_dataframe_creates_dataframe(self, exporter):
        df = exporter.to_dataframe("baseline")
        assert len(df) > 0

    def test_to_dataframe_correct_columns(self, exporter):
        df = exporter.to_dataframe("baseline")
        assert list(df.columns) == [
            "article_id", "title", "url", "tokens", "token_count"
        ]

    def test_to_dataframe_row_count(self, exporter):
        df = exporter.to_dataframe("baseline")
        assert len(df) == 2

    def test_to_dataframe_tokens_correct(self, exporter):
        df = exporter.to_dataframe("stemming")
        assert df["tokens"].iloc[0] == ["process", "ling"]
        assert df["tokens"].iloc[1] == ["comput"]

    def test_to_dataframe_token_count(self, exporter):
        df = exporter.to_dataframe("baseline")
        assert df["token_count"].iloc[0] == 2
        assert df["token_count"].iloc[1] == 1

    def test_to_dataframe_unknown_flow_raises(self, exporter):
        with pytest.raises(KeyError, match="inexistente"):
            exporter.to_dataframe("inexistente")

    def test_to_dataframe_empty_articles(self):
        exporter = DataFrameExporter(
            [], {"baseline": []}
        )
        df = exporter.to_dataframe("baseline")
        assert len(df) == 0
        assert list(df.columns) == [
            "article_id", "title", "url", "tokens", "token_count"
        ]


class TestToDataFrameAll:

    def test_to_dataframe_all_returns_dict(self, exporter):
        all_dfs = exporter.to_dataframe_all()
        assert isinstance(all_dfs, dict)

    def test_to_dataframe_all_keys_are_flow_names(self, exporter):
        all_dfs = exporter.to_dataframe_all()
        assert set(all_dfs.keys()) == {"baseline", "stemming"}

    def test_to_dataframe_all_values_are_dataframes(self, exporter):
        all_dfs = exporter.to_dataframe_all()
        import pandas as pd
        for df in all_dfs.values():
            assert isinstance(df, pd.DataFrame)


class TestToComparisonDataFrame:

    def test_to_comparison_dataframe_has_all_flow_columns(self, exporter):
        df = exporter.to_comparison_dataframe()
        assert "baseline" in df.columns
        assert "stemming" in df.columns
        assert "article_id" in df.columns
        assert "original_position" in df.columns

    def test_to_comparison_dataframe_row_count(self, exporter):
        df = exporter.to_comparison_dataframe()
        assert len(df) == 3  # 2 tokens + 1 token

    def test_to_comparison_dataframe_alignment(self, exporter):
        df = exporter.to_comparison_dataframe()
        row0 = df.iloc[0]
        assert row0["baseline"] == "processamento"
        assert row0["stemming"] == "process"

    def test_to_comparison_dataframe_baseline_required(self, sample_articles):
        exporter = DataFrameExporter(
            sample_articles, {"stemming": [["a"], ["b"]]}
        )
        with pytest.raises(RuntimeError, match="baseline"):
            exporter.to_comparison_dataframe()


class TestGetVocabularySummary:

    def test_get_vocabulary_summary_columns(self, exporter):
        df = exporter.get_vocabulary_summary()
        assert list(df.columns) == [
            "flow_name", "total_tokens", "unique_tokens",
            "type_token_ratio", "compression_ratio",
        ]

    def test_get_vocabulary_summary_row_count(self, exporter):
        df = exporter.get_vocabulary_summary()
        assert len(df) == 2  # baseline + stemming

    def test_get_vocabulary_summary_type_token_ratio(self, exporter):
        df = exporter.get_vocabulary_summary()
        baseline = df[df["flow_name"] == "baseline"]
        # 3 tokens (2+1), 3 unicos -> TTR = 3/3 = 1.0
        assert baseline["type_token_ratio"].iloc[0] == 1.0

    def test_get_vocabulary_summary_compression_ratio(self, exporter):
        df = exporter.get_vocabulary_summary()
        baseline = df[df["flow_name"] == "baseline"]
        stemming = df[df["flow_name"] == "stemming"]
        # baseline unique = 3, stemming unique = 3, compression = 1 - 3/3 = 0
        assert stemming["compression_ratio"].iloc[0] == 0.0

    def test_get_vocabulary_summary_empty(self, sample_articles):
        exporter = DataFrameExporter(
            sample_articles, {"baseline": [[], []]}
        )
        df = exporter.get_vocabulary_summary()
        assert df["total_tokens"].iloc[0] == 0
        assert df["type_token_ratio"].iloc[0] == 0.0


class TestGetProfilingSummary:

    def test_get_profiling_summary_columns(self, exporter):
        df = exporter.get_profiling_summary()
        expected = [
            "phase", "total_ms", "mean_ms", "median_ms",
            "std_ms", "min_ms", "max_ms", "total_tokens", "num_articles",
        ]
        assert list(df.columns) == expected

    def test_get_profiling_summary_empty(self, exporter):
        df = exporter.get_profiling_summary()
        assert len(df) == 0
