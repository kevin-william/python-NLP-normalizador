"""
Testes para src/normalizer.py.

Testa diretamente a classe Normalizer com entradas sintéticas.
NLTK stopwords e RSLP são baixados pelo conftest.py.
"""

import pytest

from src.normalizer import Normalizer


@pytest.fixture(scope="module")
def normalizer():
    return Normalizer()


class TestNormalizer:

    def test_case_folding(self, normalizer):
        """Todo texto é convertido para minúsculas."""
        tokens = normalizer.normalize("Processamento De Linguagem Natural")
        for t in tokens:
            assert t == t.lower(), f"Token '{t}' não está em minúsculas."

    def test_punctuation_removal(self, normalizer):
        """Pontuação é removida dos tokens."""
        tokens = normalizer.normalize("computação, linguagem! e: inteligência.")
        for t in tokens:
            assert all(c.isalnum() or c == "_" for c in t), (
                f"Token '{t}' contém pontuação inesperada."
            )

    def test_stopwords_removed(self, normalizer):
        """Tokens que são stopwords do PT-BR são removidos."""
        # "de", "e", "o", "a", "que" são stopwords comuns em português
        tokens = normalizer.normalize("de e o a que")
        assert tokens == [], f"Stopwords não removidas: {tokens}"

    def test_non_stopwords_kept(self, normalizer):
        """Tokens relevantes não são removidos."""
        tokens = normalizer.normalize("computação linguagem inteligência")
        assert "computação" in tokens
        assert "linguagem" in tokens
        assert "inteligência" in tokens

    def test_empty_input(self, normalizer):
        """Texto vazio retorna lista vazia sem erro."""
        tokens = normalizer.normalize("")
        assert tokens == []

    def test_only_stopwords(self, normalizer):
        """Texto composto apenas de stopwords retorna lista vazia."""
        # Usa apenas palavras confirmadas na lista do NLTK (pt)
        tokens = normalizer.normalize("de para com em por não")
        assert tokens == []

    def test_numbers_kept(self, normalizer):
        """Tokens numéricos são mantidos (conforme definição do projeto)."""
        tokens = normalizer.normalize("versão 3 do python")
        assert "3" in tokens

    def test_returns_list_of_strings(self, normalizer):
        """O retorno é sempre uma lista de strings."""
        result = normalizer.normalize("processamento de linguagem")
        assert isinstance(result, list)
        assert all(isinstance(t, str) for t in result)
