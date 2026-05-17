"""
Pipeline NLP.

Orquestra os fluxos registrados:
  1. Normaliza todos os artigos UMA única vez (evita reprocessamento por fluxo).
  2. Executa cada fluxo sobre os artigos normalizados em sequência.

Para adicionar um novo fluxo, basta instanciar a nova classe e incluí-la
na lista passada ao Pipeline — nenhuma alteração aqui é necessária.
"""

import logging
import time
from typing import List

from src.flows.base_flow import AbstractFlow, NormalizedArticle
from src.normalizer import Normalizer
from src.parser import Article

logger = logging.getLogger(__name__)

_LOG_EVERY = 100


class Pipeline:
    def __init__(self, flows: List[AbstractFlow]) -> None:
        self.flows = flows

    def run(self, articles: List[Article], normalizer: Normalizer) -> None:
        """
        Executa o pipeline completo.

        Args:
            articles:   Lista de artigos retornada pelo parser.
            normalizer: Instância do Normalizer compartilhada entre os fluxos.
        """
        flow_names = [f.name for f in self.flows]
        logger.info("Pipeline iniciado — fluxos: %s", flow_names)
        total_start = time.time()

        # --- Pré-normalização (executada uma única vez) ---
        normalized: List[NormalizedArticle] = []
        logger.info("Normalizando %d artigos...", len(articles))
        for i, article in enumerate(articles, 1):
            tokens = normalizer.normalize(article.content)
            normalized.append((article, tokens))
            if i % _LOG_EVERY == 0:
                pct = i / len(articles) * 100
                logger.info(
                    "Normalização: %d/%d artigos (%.1f%%)", i, len(articles), pct
                )
        logger.info("Normalização concluída — %d artigos prontos.", len(normalized))

        # --- Execução dos fluxos ---
        for flow in self.flows:
            flow.run(normalized)

        elapsed = time.time() - total_start
        logger.info(
            "Pipeline concluído — %d fluxo(s) executado(s) | tempo total: %.2fs",
            len(self.flows),
            elapsed,
        )
