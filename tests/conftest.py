"""
Fixtures compartilhadas entre todos os módulos de teste.

Garante que os recursos NLTK necessários estejam disponíveis antes
de qualquer teste ser executado.
"""

import nltk
import pytest


@pytest.fixture(scope="session", autouse=True)
def download_nltk_data():
    """Baixa stopwords e RSLP uma única vez por sessão de testes."""
    nltk.download("stopwords", quiet=True)
    nltk.download("rslp", quiet=True)
