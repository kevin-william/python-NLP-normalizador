"""
Testes para src/analyzer.py.

Valida coleta de tokens, métricas de vocabulário e exportação CSV.
Usa dados sintéticos para garantir previsibilidade dos asserts.
"""

import os

import pandas as pd
import pytest

from src.analyzer import TokenAnalyzer
from src.parser import Article


def _make_normalized_articles(n=3, tokens_per=None):
    if tokens_per is None:
        tokens_per = ["processamento", "linguagem", "natural"]
    articles = [
        Article(
            title=f"Artigo {i}",
            url=f"https://pt.wikipedia.org/wiki/Artigo_{i}",
            content="...",
        )
        for i in range(1, n + 1)
    ]
    return [(a, []) for a in articles]


@pytest.fixture
def analyzer_with_data():
    analyzer = TokenAnalyzer()
    na = _make_normalized_articles(3)
    processed = [
        ["processamento", "linguagem", "natural"],
        ["processamento", "computador"],
        ["linguagem", "natural", "inteligencia", "artificial"],
    ]
    analyzer.collect_flow_tokens(na, processed, "test_flow")
    return analyzer


class TestCollectFlowTokens:

    def test_collect_flow_tokens_creates_dataframe(self):
        analyzer = TokenAnalyzer()
        na = _make_normalized_articles(1)
        analyzer.collect_flow_tokens(na, [["a", "b"]], "f1")
        assert "f1" in analyzer._dataframes
        assert not analyzer._dataframes["f1"].empty

    def test_dataframe_columns(self, analyzer_with_data):
        df = analyzer_with_data._dataframes["test_flow"]
        assert list(df.columns) == ["article_id", "title", "token_position", "token"]

    def test_empty_flow_collects_empty_dataframe(self):
        analyzer = TokenAnalyzer()
        analyzer.collect_flow_tokens([], [], "empty")
        assert len(analyzer._dataframes["empty"]) == 0

    def test_multi_article_token_position_resets(self):
        analyzer = TokenAnalyzer()
        na = _make_normalized_articles(2, tokens_per=["a"])
        analyzer.collect_flow_tokens(na, [["x", "y"], ["z"]], "multi")
        df = analyzer._dataframes["multi"]
        positions_article1 = df[df["article_id"] == 1]["token_position"].tolist()
        positions_article2 = df[df["article_id"] == 2]["token_position"].tolist()
        assert positions_article1 == [0, 1]
        assert positions_article2 == [0]


class TestMetrics:

    def test_vocabulary_size_correct(self, analyzer_with_data):
        # Tokens unicos: processamento, linguagem, natural, computador, inteligencia, artificial = 6
        assert analyzer_with_data.vocabulary_size("test_flow") == 6

    def test_total_tokens_correct(self, analyzer_with_data):
        # 3 + 2 + 4 = 9
        assert analyzer_with_data.total_tokens("test_flow") == 9

    def test_token_frequency_top_n(self, analyzer_with_data):
        freq = analyzer_with_data.token_frequency("test_flow", n=3)
        assert len(freq) == 3
        assert list(freq.columns) == ["token", "count", "pct"]
        assert freq["count"].iloc[0] >= freq["count"].iloc[2]

    def test_token_frequency_pct_does_not_exceed_100(self, analyzer_with_data):
        freq = analyzer_with_data.token_frequency("test_flow", n=5)
        assert (freq["pct"] <= 100).all()

    def test_vocabulary_summary_has_all_flows(self):
        analyzer = TokenAnalyzer()
        na = _make_normalized_articles(1)
        analyzer.collect_flow_tokens(na, [["a", "b"]], "baseline")
        analyzer.collect_flow_tokens(na, [["a"]], "stemming")
        summary = analyzer.vocabulary_summary()
        assert len(summary) == 2
        assert set(summary["flow_name"]) == {"baseline", "stemming"}

    def test_type_token_ratio_between_0_and_1(self, analyzer_with_data):
        summary = analyzer_with_data.vocabulary_summary()
        row = summary[summary["flow_name"] == "test_flow"].iloc[0]
        assert 0 <= row["type_token_ratio"] <= 1

    def test_tokens_per_article_stats(self, analyzer_with_data):
        stats = analyzer_with_data.tokens_per_article_stats("test_flow")
        assert "count" in stats.index
        assert "mean" in stats.index
        assert stats["mean"] == 3.0

    def test_uncollected_flow_raises_keyerror(self):
        analyzer = TokenAnalyzer()
        with pytest.raises(KeyError, match="nao_existe"):
            analyzer.vocabulary_size("nao_existe")


class TestExport:

    def test_export_token_frequency_creates_file(self, analyzer_with_data, tmp_path):
        out = str(tmp_path / "freq.csv")
        analyzer_with_data.export_token_frequency("test_flow", out)
        assert os.path.exists(out)
        df = pd.read_csv(out)
        assert not df.empty

    def test_export_vocabulary_summary_creates_file(self, analyzer_with_data, tmp_path):
        out = str(tmp_path / "summary.csv")
        analyzer_with_data.export_vocabulary_summary(out)
        assert os.path.exists(out)
        df = pd.read_csv(out)
        assert "flow_name" in df.columns
