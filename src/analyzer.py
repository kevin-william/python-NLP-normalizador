"""
Análise estatística de tokens com pandas.

Constrói DataFrames com todos os tokens processados por fluxo e extrai
métricas quantitativas: tamanho de vocabulário, frequência de tokens,
type-token ratio, taxa de compressão e estatísticas por artigo.

DataFrame interno (um por fluxo):
    ┌────────────┬───────────┬───────────────┬──────────────┐
    │ article_id │ title     │ token_position │ token        │
    ├────────────┼───────────┼───────────────┼──────────────┤
    │ 1          │ "Cor"     │ 0             │ "luz"        │
    │ 1          │ "Cor"     │ 1             │ "espectro"   │
    │ 2          │ "Física"  │ 0             │ "átomo"      │
    └────────────┴───────────┴───────────────┴──────────────┘
"""

import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.flows.base_flow import NormalizedArticle

logger = logging.getLogger(__name__)


class TokenAnalyzer:
    def __init__(self) -> None:
        self._dataframes: Dict[str, pd.DataFrame] = {}

    # ----------------------------------------------------------------
    # Coleta
    # ----------------------------------------------------------------

    def collect_flow_tokens(
        self,
        normalized_articles: List[NormalizedArticle],
        processed_tokens: List[List[str]],
        flow_name: str,
    ) -> None:
        records = []
        for i, ((article, _), tokens) in enumerate(
            zip(normalized_articles, processed_tokens), 1
        ):
            for pos, token in enumerate(tokens):
                records.append({
                    "article_id": i,
                    "title": article.title,
                    "token_position": pos,
                    "token": token,
                })
        self._dataframes[flow_name] = pd.DataFrame(records)
        logger.debug(
            "[TokenAnalyzer] Fluxo '%s': %d tokens coletados em DataFrame.",
            flow_name,
            len(self._dataframes[flow_name]),
        )

    # ----------------------------------------------------------------
    # Métricas
    # ----------------------------------------------------------------

    def vocabulary_size(self, flow_name: str) -> int:
        self._check_flow(flow_name)
        return self._dataframes[flow_name]["token"].nunique()

    def total_tokens(self, flow_name: str) -> int:
        self._check_flow(flow_name)
        return len(self._dataframes[flow_name])

    def token_frequency(self, flow_name: str, n: int = 20) -> pd.DataFrame:
        self._check_flow(flow_name)
        df = self._dataframes[flow_name]
        total = len(df)
        counts = (
            df["token"]
            .value_counts()
            .head(n)
            .reset_index()
        )
        counts.columns = ["token", "count"]
        counts["pct"] = (counts["count"] / total * 100).round(2)
        return counts

    def vocabulary_summary(self) -> pd.DataFrame:
        if not self._dataframes:
            raise RuntimeError("Nenhum fluxo foi coletado.")

        baseline_name = "baseline"
        baseline_unique = (
            self.vocabulary_size(baseline_name)
            if baseline_name in self._dataframes
            else None
        )

        rows = []
        for name in self._dataframes:
            total = self.total_tokens(name)
            unique = self.vocabulary_size(name)
            rows.append({
                "flow_name": name,
                "total_tokens": total,
                "unique_tokens": unique,
                "type_token_ratio": round(unique / total, 4) if total else 0.0,
                "compression_ratio": (
                    round(1 - unique / baseline_unique, 4)
                    if baseline_unique and baseline_unique > 0
                    else 0.0
                ),
            })
        return pd.DataFrame(rows)

    def tokens_per_article_stats(self, flow_name: str) -> pd.Series:
        self._check_flow(flow_name)
        return (
            self._dataframes[flow_name]
            .groupby("article_id")
            .size()
            .describe()
        )

    # ----------------------------------------------------------------
    # Exportação
    # ----------------------------------------------------------------

    def export_token_frequency(self, flow_name: str, path: str) -> None:
        self._check_flow(flow_name)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        total = len(self._dataframes[flow_name])
        freq = (
            self._dataframes[flow_name]["token"]
            .value_counts()
            .reset_index()
        )
        freq.columns = ["token", "count"]
        freq["pct"] = (freq["count"] / total * 100).round(2)
        freq.to_csv(out, index=False, encoding="utf-8")
        logger.info("[TokenAnalyzer] Frequência exportada: %s", out)

    def export_vocabulary_summary(self, path: str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.vocabulary_summary().to_csv(out, index=False, encoding="utf-8")
        logger.info("[TokenAnalyzer] Resumo de vocabulário exportado: %s", out)

    # ----------------------------------------------------------------
    # Auxiliares
    # ----------------------------------------------------------------

    def _check_flow(self, flow_name: str) -> None:
        if flow_name not in self._dataframes:
            raise KeyError(f"Fluxo '{flow_name}' não foi coletado.")
