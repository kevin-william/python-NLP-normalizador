"""
Fluxo 4 — Lemmatização + Stemming.

Combina os dois fluxos anteriores na sequência:
  1. Lemmatização via spaCy  — extrai a forma canônica de cada token.
  2. Stemming via NLTK RSLP  — reduz o lema ao seu radical.
"""

import logging
from typing import List

import nltk

from src.flows.base_flow import AbstractFlow

logger = logging.getLogger(__name__)


class LemmaStemFlow(AbstractFlow):
    name = "lemma_stem"
    output_file = "output/flow_lemma_stem.txt"

    def __init__(self) -> None:
        self._nlp = self._load_model()
        self._stemmer = self._load_stemmer()
        logger.debug("[%s] spaCy e RSLPStemmer carregados.", self.name)

    @staticmethod
    def _load_model():
        try:
            import spacy

            return spacy.load("pt_core_news_sm", exclude=["ner", "senter"])
        except OSError:
            raise RuntimeError(
                "Modelo spaCy 'pt_core_news_sm' não encontrado. "
                "Execute: python -m spacy download pt_core_news_sm"
            )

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
        if not tokens:
            return []
        text = " ".join(tokens)
        doc = self._nlp(text)
        lemmas = [token.lemma_ for token in doc if not token.is_space and token.lemma_.strip()]
        return [self._stemmer.stem(lemma) for lemma in lemmas if lemma.strip()]
