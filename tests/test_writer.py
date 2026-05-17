"""
Testes para src/writer.py.

Valida escrita estruturada em Parquet, CSV e formato legado TXT.
Usa tmp_path para não poluir o disco.
"""

import os

import pandas as pd
import pytest

from src.parser import Article
from src.writer import OutputWriter


def _make_articles(n=3):
    return [
        Article(
            title=f"Artigo {i}",
            url=f"https://pt.wikipedia.org/wiki/Artigo_{i}",
            content=f"Corpo do artigo {i}.",
        )
        for i in range(1, n + 1)
    ]


def _make_tokens(n_articles=3, tokens_per=5):
    return [
        [f"token{j}" for j in range(tokens_per)]
        for _ in range(n_articles)
    ]


class TestWriteParquet:

    def test_write_parquet_creates_file(self, tmp_path):
        out = str(tmp_path / "test.parquet")
        OutputWriter.write_parquet(_make_articles(), _make_tokens(), out)
        assert os.path.exists(out)

    def test_write_parquet_correct_columns(self, tmp_path):
        out = str(tmp_path / "test.parquet")
        OutputWriter.write_parquet(_make_articles(), _make_tokens(), out)
        df = pd.read_parquet(out)
        assert list(df.columns) == ["title", "url", "tokens"]

    def test_write_parquet_row_count(self, tmp_path):
        out = str(tmp_path / "test.parquet")
        OutputWriter.write_parquet(_make_articles(5), _make_tokens(5), out)
        df = pd.read_parquet(out)
        assert len(df) == 5

    def test_write_parquet_tokens_are_list(self, tmp_path):
        out = str(tmp_path / "test.parquet")
        OutputWriter.write_parquet(_make_articles(1), [["a", "b", "c"]], out)
        df = pd.read_parquet(out)
        assert list(df["tokens"].iloc[0]) == ["a", "b", "c"]

    def test_read_parquet_roundtrip(self, tmp_path):
        out = str(tmp_path / "test.parquet")
        articles = _make_articles(2)
        tokens = [["tokenA", "tokenB"], ["tokenC"]]
        OutputWriter.write_parquet(articles, tokens, out)
        df = OutputWriter.read_parquet(out)
        assert df["title"].iloc[0] == articles[0].title
        assert df["url"].iloc[1] == articles[1].url
        assert list(df["tokens"].iloc[0]) == tokens[0]

    def test_empty_articles_writes_empty_parquet(self, tmp_path):
        out = str(tmp_path / "empty.parquet")
        OutputWriter.write_parquet([], [], out)
        df = pd.read_parquet(out)
        assert len(df) == 0
        assert list(df.columns) == ["title", "url", "tokens"]

    def test_output_directory_created(self, tmp_path):
        out = str(tmp_path / "sub" / "deep" / "test.parquet")
        OutputWriter.write_parquet(_make_articles(1), _make_tokens(1), out)
        assert os.path.exists(out)


class TestWriteCSV:

    def test_write_csv_creates_file(self, tmp_path):
        out = str(tmp_path / "test.csv")
        OutputWriter.write_csv(_make_articles(), _make_tokens(), out)
        assert os.path.exists(out)

    def test_write_csv_correct_columns(self, tmp_path):
        out = str(tmp_path / "test.csv")
        OutputWriter.write_csv(_make_articles(), _make_tokens(), out)
        df = pd.read_csv(out)
        assert list(df.columns) == ["title", "url", "tokens_str"]

    def test_write_csv_tokens_str_format(self, tmp_path):
        out = str(tmp_path / "test.csv")
        OutputWriter.write_csv(_make_articles(1), [["a", "b"]], out)
        df = pd.read_csv(out)
        assert df["tokens_str"].iloc[0] == "a b"

    def test_write_csv_row_count(self, tmp_path):
        out = str(tmp_path / "test.csv")
        OutputWriter.write_csv(_make_articles(4), _make_tokens(4), out)
        df = pd.read_csv(out)
        assert len(df) == 4


class TestWriteTxtLegacy:

    def test_write_txt_creates_file(self, tmp_path):
        out = str(tmp_path / "test.txt")
        OutputWriter.write_txt_legacy(_make_articles(), _make_tokens(), out)
        assert os.path.exists(out)

    def test_write_txt_legacy_format(self, tmp_path):
        out = str(tmp_path / "test.txt")
        tokens = [["luz", "espectro"]]
        OutputWriter.write_txt_legacy(_make_articles(1), tokens, out)
        with open(out, encoding="utf-8") as fh:
            content = fh.read()
        assert "Artigo 1" in content
        assert "|" in content
        assert "luz espectro" in content

    def test_write_txt_line_count(self, tmp_path):
        out = str(tmp_path / "test.txt")
        OutputWriter.write_txt_legacy(_make_articles(3), _make_tokens(3), out)
        with open(out, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        assert len(lines) == 3

    def test_empty_articles_writes_empty_file(self, tmp_path):
        out = str(tmp_path / "empty.txt")
        OutputWriter.write_txt_legacy([], [], out)
        with open(out, encoding="utf-8") as fh:
            content = fh.read()
        assert content == ""
