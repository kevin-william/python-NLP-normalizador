"""
Pipeline NLP.

Orquestra os fluxos registrados:
  1. Normaliza todos os artigos UMA única vez (evita reprocessamento por fluxo).
  2. Executa cada fluxo sobre os artigos normalizados em sequência.
  3. Alimenta TokenAnalyzer, FlowComparator e Profiler com dados de cada fluxo.
  4. Exporta análises estatísticas e métricas de performance.
  5. Expõe API de DataFrames para acesso programático.

Para adicionar um novo fluxo, basta instanciar a nova classe e incluí-la
na lista passada ao Pipeline — nenhuma alteração aqui é necessária.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.analyzer import TokenAnalyzer
from src.comparator import FlowComparator
from src.dataframe_exporter import DataFrameExporter
from src.flows.base_flow import AbstractFlow, NormalizedArticle
from src.normalizer import Normalizer
from src.parser import Article
from src.profiler import Profiler

logger = logging.getLogger(__name__)

_LOG_EVERY = 100
_ANALYSIS_DIR = "output/analysis"


class Pipeline:
    def __init__(
        self,
        flows: List[AbstractFlow],
        use_batch_normalization: bool = False,
    ) -> None:
        self.flows = flows
        self.use_batch_normalization = use_batch_normalization
        self._analyzer = TokenAnalyzer()
        self._comparator = FlowComparator()
        self._profiler = Profiler()
        self._articles: List[Article] = []
        self._flow_outputs: Dict[str, List[List[str]]] = {}

    # ------------------------------------------------------------------
    # Propriedades de acesso (usadas por main.py após execução)
    # ------------------------------------------------------------------

    @property
    def analyzer(self) -> TokenAnalyzer:
        return self._analyzer

    @property
    def comparator(self) -> FlowComparator:
        return self._comparator

    @property
    def profiler(self) -> Profiler:
        return self._profiler

    # ------------------------------------------------------------------
    # API de DataFrames (acesso programático)
    # ------------------------------------------------------------------

    def get_exporter(self) -> DataFrameExporter:
        return DataFrameExporter(self._articles, self._flow_outputs)

    def to_dataframe(self, flow_name: str) -> pd.DataFrame:
        return self.get_exporter().to_dataframe(flow_name)

    def to_dataframe_all(self) -> Dict[str, pd.DataFrame]:
        return self.get_exporter().to_dataframe_all()

    def to_comparison_dataframe(self) -> pd.DataFrame:
        return self.get_exporter().to_comparison_dataframe()

    def get_vocabulary_summary(self) -> pd.DataFrame:
        return self.get_exporter().get_vocabulary_summary()

    # ------------------------------------------------------------------
    # Execução
    # ------------------------------------------------------------------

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

        # --- Armazena referências para API de DataFrames ---
        self._articles = articles
        self._flow_outputs = {}

        # --- Pré-normalização (executada uma única vez) ---
        normalized = self._normalize_all(articles, normalizer)

        # --- Execução dos fluxos ---
        for flow in self.flows:
            self._profiler.record_article(
                phase=flow.name,
                article_id=0,
                before_count=0,
                after_count=0,
                elapsed_ms=0.0,
            )
            phase_start = time.time()
            processed_tokens = flow.run(normalized)
            phase_elapsed = (time.time() - phase_start) * 1000

            self._profiler.record_article(
                phase=flow.name,
                article_id=0,
                before_count=sum(len(na[1]) for na in normalized),
                after_count=sum(len(pt) for pt in processed_tokens),
                elapsed_ms=phase_elapsed,
            )
            self._flow_outputs[flow.name] = processed_tokens
            self._analyzer.collect_flow_tokens(normalized, processed_tokens, flow.name)

        # --- Comparação entre fluxos ---
        if self._flow_outputs:
            article_titles = [na[0].title for na in normalized]
            self._comparator.build(self._flow_outputs, article_titles=article_titles)

        # --- Exportação ---
        self._export_analysis()

        elapsed = time.time() - total_start
        logger.info(
            "Pipeline concluído — %d fluxo(s) executado(s) | tempo total: %.2fs",
            len(self.flows),
            elapsed,
        )

    # ------------------------------------------------------------------
    # Auxiliares
    # ------------------------------------------------------------------

    def _normalize_all(
        self, articles: List[Article], normalizer: Normalizer
    ) -> List[NormalizedArticle]:
        logger.info("Normalizando %d artigos...", len(articles))

        if self.use_batch_normalization:
            texts = [a.content for a in articles]
            all_tokens = normalizer.normalize_batch(texts)
            normalized = list(zip(articles, all_tokens))
        else:
            normalized = []
            for i, article in enumerate(articles, 1):
                tokens = normalizer.normalize(article.content)
                normalized.append((article, tokens))
                if i % _LOG_EVERY == 0:
                    pct = i / len(articles) * 100
                    logger.info(
                        "Normalização: %d/%d artigos (%.1f%%)", i, len(articles), pct
                    )

        logger.info("Normalização concluída — %d artigos prontos.", len(normalized))
        return normalized

    def _export_analysis(self) -> None:
        Path(_ANALYSIS_DIR).mkdir(parents=True, exist_ok=True)

        try:
            for flow_name in [f.name for f in self.flows]:
                self._analyzer.export_token_frequency(
                    flow_name, f"{_ANALYSIS_DIR}/token_frequency_{flow_name}.csv"
                )
        except Exception as exc:
            logger.warning("Falha ao exportar frequência de tokens: %s", exc)

        try:
            self._analyzer.export_vocabulary_summary(
                f"{_ANALYSIS_DIR}/vocabulary_summary.csv"
            )
        except Exception as exc:
            logger.warning("Falha ao exportar resumo de vocabulário: %s", exc)

        try:
            self._comparator.export(f"{_ANALYSIS_DIR}/flow_comparison.csv")
        except Exception as exc:
            logger.warning("Falha ao exportar comparação de fluxos: %s", exc)

        try:
            self._profiler.export(
                f"{_ANALYSIS_DIR}/profiling_data.csv",
                f"{_ANALYSIS_DIR}/profiling_summary.csv",
            )
        except Exception as exc:
            logger.warning("Falha ao exportar profiling: %s", exc)
