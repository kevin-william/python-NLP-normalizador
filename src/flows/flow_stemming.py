"""
Fluxo 2 — Stemming com NLTK (RSLPStemmer).

Aplica o algoritmo RSLP (Removedor de Sufixos da Língua Portuguesa) sobre
os tokens normalizados, reduzindo cada palavra ao seu radical.
"""

import logging
from typing import List

import nltk

from src.flows.base_flow import AbstractFlow

logger = logging.getLogger(__name__)


class StemmingFlow(AbstractFlow):
    name = "stemming"
    output_file = "output/flow_stemming.txt"

    def __init__(self) -> None:
        self._stemmer = self._load_stemmer()
        logger.debug("[%s] RSLPStemmer carregado.", self.name)

    @staticmethod
    def _load_stemmer():
        try:
            from nltk.stem import RSLPStemmer

            return RSLPStemmer()
        except LookupError:
            logger.warning("NLTK RSLP não encontrado — baixando...")
            nltk.download("rslp", quiet=True)
            from nltk.stem import RSLPStemmer

            return RSLPStemmer()

    def process(self, tokens: List[str]) -> List[str]:
        return [self._stemmer.stem(t) for t in tokens if t.strip()]
