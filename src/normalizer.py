"""
Normalização de texto para NLP.

Etapas aplicadas (nesta ordem):
  1. Case folding  — converte para minúsculas.
  2. Limpeza       — remove pontuação e caracteres especiais.
  3. Tokenização   — split por espaço.
  4. Stopwords     — remove stopwords do português (NLTK).
"""

import logging
import re
from typing import List

import nltk

logger = logging.getLogger(__name__)

# Padrão: mantém letras Unicode, dígitos e espaços; remove todo o resto.
_CLEAN_PATTERN = re.compile(r"[^\w\s]", flags=re.UNICODE)
_MULTI_SPACE = re.compile(r"\s+")


class Normalizer:
    def __init__(self) -> None:
        self._stopwords = self._load_stopwords()
        logger.debug("Normalizer pronto com %d stopwords.", len(self._stopwords))

    # ------------------------------------------------------------------
    # Stopwords
    # ------------------------------------------------------------------

    @staticmethod
    def _load_stopwords() -> frozenset:
        try:
            from nltk.corpus import stopwords

            return frozenset(stopwords.words("portuguese"))
        except LookupError:
            logger.warning("NLTK stopwords não encontradas — baixando...")
            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords

            return frozenset(stopwords.words("portuguese"))

    # ------------------------------------------------------------------
    # Normalização
    # ------------------------------------------------------------------

    def normalize(self, text: str) -> List[str]:
        """
        Normaliza um texto bruto e retorna lista de tokens limpos.

        Args:
            text: Corpo bruto do artigo.

        Returns:
            Lista de tokens após case folding, limpeza e remoção de stopwords.
        """
        # 1. Case folding
        text = text.lower()

        # 2. Remove pontuação / chars especiais; underscores viram espaço
        text = _CLEAN_PATTERN.sub(" ", text)
        text = text.replace("_", " ")
        text = _MULTI_SPACE.sub(" ", text).strip()

        # 3. Tokenização
        tokens = text.split()
        before = len(tokens)

        # 4. Remove stopwords
        tokens = [t for t in tokens if t not in self._stopwords]
        after = len(tokens)

        logger.debug("Tokens antes: %d | após stopwords: %d", before, after)
        return tokens
