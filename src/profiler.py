"""
Profiling de performance com pandas.

Coleta métricas de tempo e contagem de tokens durante a execução do pipeline
e as armazena em DataFrames para análise granular por artigo e por fase.

DataFrame de métricas (um por artigo/fase):
    ┌────────────┬──────────┬────────────┬──────────────┬──────────────┬──────────────┐
    │ article_id │ phase    │ timestamp  │ elapsed_ms   │ tokens_before│ tokens_after │
    ├────────────┼──────────┼────────────┼──────────────┼──────────────┼──────────────┤
    │ 1          │ norm     │ 1.68e9     │ 0.45         │ 0            │ 98           │
    │ 1          │ baseline │ 1.68e9     │ 0.01         │ 98           │ 98           │
    └────────────┴──────────┴────────────┴──────────────┴──────────────┴──────────────┘
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class Profiler:
    def __init__(self) -> None:
        self._records: List[Dict] = []

    # ----------------------------------------------------------------
    # Coleta
    # ----------------------------------------------------------------

    def record_article(
        self,
        phase: str,
        article_id: int,
        before_count: int,
        after_count: int,
        elapsed_ms: Optional[float] = None,
    ) -> None:
        self._records.append({
            "article_id": article_id,
            "phase": phase,
            "timestamp": time.time(),
            "elapsed_ms": round(elapsed_ms, 4) if elapsed_ms is not None else 0.0,
            "tokens_before": before_count,
            "tokens_after": after_count,
        })

    # ----------------------------------------------------------------
    # Análise
    # ----------------------------------------------------------------

    @property
    def dataframe(self) -> pd.DataFrame:
        if not self._records:
            return pd.DataFrame(columns=[
                "article_id", "phase", "timestamp", "elapsed_ms",
                "tokens_before", "tokens_after",
            ])
        return pd.DataFrame(self._records)

    def phase_summary(self) -> pd.DataFrame:
        df = self.dataframe
        if df.empty:
            return pd.DataFrame()
        return (
            df.groupby("phase")
            .agg(
                total_ms=("elapsed_ms", "sum"),
                mean_ms=("elapsed_ms", "mean"),
                median_ms=("elapsed_ms", "median"),
                std_ms=("elapsed_ms", "std"),
                min_ms=("elapsed_ms", "min"),
                max_ms=("elapsed_ms", "max"),
                total_tokens=("tokens_after", "sum"),
                num_articles=("article_id", "nunique"),
            )
            .reset_index()
        )

    def slowest_articles(self, phase: str, n: int = 10) -> pd.DataFrame:
        df = self.dataframe
        if df.empty:
            return pd.DataFrame()
        return (
            df[df["phase"] == phase]
            .nlargest(n, "elapsed_ms")
            .reset_index(drop=True)
        )

    def tokens_per_second(self, phase: str) -> float:
        summary = self.phase_summary()
        if summary.empty or "phase" not in summary.columns:
            return 0.0
        row = summary[summary["phase"] == phase]
        if row.empty:
            return 0.0
        total_ms = row.iloc[0]["total_ms"]
        total_tokens = row.iloc[0]["total_tokens"]
        return round(total_tokens / (total_ms / 1000), 2) if total_ms > 0 else 0.0

    # ----------------------------------------------------------------
    # Exportação
    # ----------------------------------------------------------------

    def export(self, data_path: str, summary_path: str) -> None:
        for path in [data_path, summary_path]:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.dataframe.to_csv(data_path, index=False, encoding="utf-8")
        self.phase_summary().to_csv(summary_path, index=False, encoding="utf-8")
        logger.info(
            "[Profiler] Métricas exportadas: %s, %s", data_path, summary_path
        )
