"""
Fluxo 3 — Lemmatização com spaCy.

Utiliza o modelo pt_core_news_sm para extrair o lema de cada token.
Os tokens normalizados são reunidos em texto, processados pelo pipeline
spaCy e os lemas são extraídos de cada token do doc resultante.
"""

import logging
from typing import List

from src.flows.base_flow import AbstractFlow

logger = logging.getLogger(__name__)


class LemmatizationFlow(AbstractFlow):
    name = "lemmatization"
    output_file = "output/flow_lemmatization.txt"

    def __init__(self) -> None:
        self._nlp = self._load_model()
        logger.debug("[%s] Modelo spaCy carregado.", self.name)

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

    def process(self, tokens: List[str]) -> List[str]:
        if not tokens:
            return []
        text = " ".join(tokens)
        doc = self._nlp(text)
        return [token.lemma_ for token in doc if not token.is_space and token.lemma_.strip()]
