"""
Testes para os fluxos NLP (src/flows/).

Estratégia:
  - BaselineFlow e StemmingFlow: testados com NLTK real (leve).
  - LemmatizationFlow e LemmaStemFlow: spaCy é mockado para evitar
    dependência do modelo de ~100 MB nos testes unitários.
  - Testes de integração de output usam tmp_path para não poluir o disco.
"""

import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.flows.base_flow import AbstractFlow
from src.flows.flow_baseline import BaselineFlow
from src.flows.flow_lemma_stem import LemmaStemFlow
from src.flows.flow_lemmatization import LemmatizationFlow
from src.flows.flow_stemming import StemmingFlow
from src.parser import Article


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_article(title="Teste", content="processamento linguagem"):
    return Article(title=title, url="https://example.com", content=content)


def _normalized(articles, tokens_per_article=None):
    """Cria lista de (Article, tokens) para testes."""
    if tokens_per_article is None:
        tokens_per_article = ["processamento", "linguagem", "natural"]
    return [(a, list(tokens_per_article)) for a in articles]


def _mock_spacy_nlp(mocker_or_patcher, lemmas):
    """Retorna um mock de spacy.load que produz lemas fixos."""
    mock_token = MagicMock()
    mock_token.is_space = False

    mock_doc = []
    for lemma in lemmas:
        t = MagicMock()
        t.is_space = False
        t.lemma_ = lemma
        mock_doc.append(t)

    mock_nlp = MagicMock(return_value=mock_doc)
    return mock_nlp


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------

class TestBaselineFlow:

    def test_passthrough(self):
        """Fluxo 1 não altera os tokens normalizados."""
        flow = BaselineFlow()
        tokens = ["processamento", "linguagem", "natural"]
        assert flow.process(tokens) == tokens

    def test_empty_input(self):
        """Lista vazia retorna lista vazia."""
        assert BaselineFlow().process([]) == []

    def test_output_file_created(self, tmp_path):
        """Após run(), o arquivo de saída é criado."""
        flow = BaselineFlow()
        flow.output_file = str(tmp_path / "baseline.txt")
        articles = [_make_article()]
        flow.run(_normalized(articles))
        assert os.path.exists(flow.output_file)

    def test_output_file_has_correct_lines(self, tmp_path):
        """Arquivo de saída tem uma linha por artigo."""
        flow = BaselineFlow()
        flow.output_file = str(tmp_path / "baseline.txt")
        articles = [_make_article("A"), _make_article("B"), _make_article("C")]
        flow.run(_normalized(articles))
        with open(flow.output_file, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        assert len(lines) == 3

    def test_output_line_format(self, tmp_path):
        """Cada linha segue o formato 'título | tokens'."""
        flow = BaselineFlow()
        flow.output_file = str(tmp_path / "baseline.txt")
        articles = [_make_article("Cor")]
        flow.run(_normalized(articles, ["luz", "espectro"]))
        with open(flow.output_file, encoding="utf-8") as fh:
            line = fh.readline()
        assert "Cor" in line
        assert "|" in line
        assert "luz" in line

    def test_run_returns_processed_tokens(self):
        """run() retorna List[List[str]] com os tokens processados."""
        flow = BaselineFlow()
        tokens = ["processamento", "linguagem"]
        result = flow.run(_normalized([_make_article()], tokens))
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0] == tokens

    def test_parquet_output_created(self, tmp_path):
        """run() cria arquivo .parquet junto com .txt."""
        flow = BaselineFlow()
        flow.output_file = str(tmp_path / "baseline.txt")
        parquet_path = str(tmp_path / "baseline.parquet")
        flow.run(_normalized([_make_article()], ["token1", "token2"]))
        assert os.path.exists(parquet_path)

    def test_parquet_output_has_correct_data(self, tmp_path):
        """Parquet tem colunas title, url, tokens com os dados corretos."""
        flow = BaselineFlow()
        flow.output_file = str(tmp_path / "baseline.txt")
        parquet_path = str(tmp_path / "baseline.parquet")
        tokens = ["luz", "espectro"]
        flow.run(_normalized([_make_article("Cor")], tokens))
        df = pd.read_parquet(parquet_path)
        assert list(df.columns) == ["title", "url", "tokens"]
        assert df["title"].iloc[0] == "Cor"
        assert list(df["tokens"].iloc[0]) == tokens


# ---------------------------------------------------------------------------
# Stemming
# ---------------------------------------------------------------------------

class TestStemmingFlow:

    def test_stemming_transforms_tokens(self):
        """Stemming produz tokens diferentes (ou iguais) — nenhum erro."""
        flow = StemmingFlow()
        tokens = ["processamento", "linguagem", "computadores"]
        result = flow.process(tokens)
        assert isinstance(result, list)
        assert len(result) == len(tokens)

    def test_stemming_deterministic(self):
        """Mesmo input → mesmo output."""
        flow = StemmingFlow()
        tokens = ["aprendizado", "máquina", "processamento"]
        assert flow.process(tokens) == flow.process(tokens)

    def test_stemming_reduces_or_equals_length(self):
        """Stems são ≤ comprimento do token original."""
        flow = StemmingFlow()
        tokens = ["processamento", "linguagem", "computadores"]
        for orig, stem in zip(tokens, flow.process(tokens)):
            assert len(stem) <= len(orig), (
                f"Stem '{stem}' maior que token original '{orig}'"
            )

    def test_empty_input(self):
        assert StemmingFlow().process([]) == []

    def test_empty_string_token_does_not_crash(self):
        """Regressão: RSLP lança IndexError ao receber string vazia — deve ser ignorada."""
        flow = StemmingFlow()
        result = flow.process(["", "computação", ""])
        assert "" not in result
        assert all(len(t) > 0 for t in result)

    def test_whitespace_only_token_does_not_crash(self):
        """Tokens compostos apenas de espaços devem ser ignorados pelo stemmer."""
        flow = StemmingFlow()
        result = flow.process(["  ", "linguagem", " "])
        assert all(t.strip() != "" for t in result)

    def test_output_file_created(self, tmp_path):
        flow = StemmingFlow()
        flow.output_file = str(tmp_path / "stemming.txt")
        flow.run(_normalized([_make_article()]))
        assert os.path.exists(flow.output_file)


# ---------------------------------------------------------------------------
# Lemmatization (spaCy mockado)
# ---------------------------------------------------------------------------

class TestLemmatizationFlow:

    def _make_flow_with_mock_nlp(self, lemmas):
        with patch("spacy.load") as mock_load:
            mock_load.return_value = _mock_spacy_nlp(None, lemmas)
            flow = LemmatizationFlow()
        return flow

    def test_lemmatization_returns_lemmas(self):
        """process() retorna os lemas produzidos pelo modelo spaCy."""
        expected_lemmas = ["processar", "língua", "natural"]
        flow = self._make_flow_with_mock_nlp(expected_lemmas)
        tokens = ["processamento", "linguagem", "natural"]
        result = flow.process(tokens)
        assert result == expected_lemmas

    def test_empty_input(self):
        """Lista vazia retorna lista vazia sem chamar spaCy."""
        with patch("spacy.load") as mock_load:
            mock_load.return_value = MagicMock()
            flow = LemmatizationFlow()
        assert flow.process([]) == []

    def test_output_file_created(self, tmp_path):
        """Arquivo de saída é criado após run()."""
        expected_lemmas = ["processar", "língua"]
        with patch("spacy.load") as mock_load:
            mock_load.return_value = _mock_spacy_nlp(None, expected_lemmas)
            flow = LemmatizationFlow()
        flow.output_file = str(tmp_path / "lemma.txt")
        flow.run(_normalized([_make_article()], ["processamento", "língua"]))
        assert os.path.exists(flow.output_file)

    def test_model_not_found_raises_runtime_error(self):
        """OSError do spaCy é convertido em RuntimeError com mensagem clara."""
        with patch("spacy.load", side_effect=OSError("model not found")):
            with pytest.raises(RuntimeError, match="pt_core_news_sm"):
                LemmatizationFlow()

    def test_empty_lemma_from_spacy_is_filtered(self):
        """Regressão: lemas vazios produzidos pelo spaCy devem ser descartados."""
        lemmas_with_empty = ["processar", "", "natural"]
        flow = self._make_flow_with_mock_nlp(lemmas_with_empty)
        result = flow.process(["processamento", "vazio", "natural"])
        assert "" not in result
        assert all(len(t) > 0 for t in result)


# ---------------------------------------------------------------------------
# LemmaStem (spaCy mockado + RSLP real)
# ---------------------------------------------------------------------------

class TestLemmaStemFlow:

    def _make_flow(self, lemmas):
        with patch("spacy.load") as mock_load:
            mock_load.return_value = _mock_spacy_nlp(None, lemmas)
            flow = LemmaStemFlow()
        return flow

    def test_applies_lemma_then_stem(self):
        """Fluxo 4 aplica lemmatização e depois stemming."""
        lemmas = ["processar", "língua"]
        flow = self._make_flow(lemmas)
        tokens = ["processamento", "linguagem"]
        result = flow.process(tokens)
        # O resultado deve ter o mesmo tamanho dos lemas (1 stem por lema)
        assert len(result) == len(lemmas)

    def test_empty_input(self):
        with patch("spacy.load") as mock_load:
            mock_load.return_value = MagicMock()
            flow = LemmaStemFlow()
        assert flow.process([]) == []

    def test_output_file_created(self, tmp_path):
        lemmas = ["processar", "língua"]
        flow = self._make_flow(lemmas)
        flow.output_file = str(tmp_path / "lemma_stem.txt")
        flow.run(_normalized([_make_article()], ["processamento", "língua"]))
        assert os.path.exists(flow.output_file)

    def test_empty_lemma_from_spacy_does_not_crash_stemmer(self):
        """Regressão: lema vazio do spaCy causava IndexError no RSLP (string index out of range)."""
        lemmas_with_empty = ["processar", "", "língua"]
        flow = self._make_flow(lemmas_with_empty)
        # Não deve lançar exceção
        result = flow.process(["processamento", "vazio", "linguagem"])
        assert "" not in result
        assert all(len(t) > 0 for t in result)

    def test_whitespace_lemma_does_not_crash_stemmer(self):
        """Regressão: lema com só espaços também deve ser descartado antes do RSLP."""
        lemmas_with_space = ["processar", "  ", "língua"]
        flow = self._make_flow(lemmas_with_space)
        result = flow.process(["processamento", "vazio", "linguagem"])
        assert all(t.strip() != "" for t in result)


# ---------------------------------------------------------------------------
# Extensibilidade — novo fluxo pode ser registrado sem alterar código base
# ---------------------------------------------------------------------------

class TestExtensibility:

    def test_new_flow_can_be_registered(self, tmp_path):
        """Subclasse customizada de AbstractFlow funciona no pipeline."""

        class UpperFlow(AbstractFlow):
            name = "upper"
            output_file = str(tmp_path / "upper.txt")

            def process(self, tokens):
                return [t.upper() for t in tokens]

        from src.pipeline import Pipeline
        from src.normalizer import Normalizer

        flow = UpperFlow()
        articles = [_make_article("Teste")]
        normalizer = Normalizer()
        pipeline = Pipeline([flow])
        pipeline.run(articles, normalizer)

        assert os.path.exists(flow.output_file)
        with open(flow.output_file, encoding="utf-8") as fh:
            content = fh.read()
        # Os tokens devem estar em maiúsculas
        parts = content.split("|", 1)
        if len(parts) == 2:
            token_part = parts[1].strip()
            if token_part:
                assert token_part == token_part.upper()
