"""
Exportação de dados processados como pandas DataFrame.

Fornece API para acesso programático aos dados do pipeline
sem necessidade de ler arquivos do disco.
"""

import logging
from typing import Dict, List

import pandas as pd

from src.parser import Article

logger = logging.getLogger(__name__)


class DataFrameExporter:
    def __init__(
        self,
        articles: List[Article],
        flow_outputs: Dict[str, List[List[str]]],
    ) -> None:
        self._articles = articles
        self._flow_outputs = flow_outputs

    # ----------------------------------------------------------------
    # DataFrames de fluxos individuais
    # ----------------------------------------------------------------

    def to_dataframe(self, flow_name: str) -> pd.DataFrame:
        if flow_name not in self._flow_outputs:
            raise KeyError(
                f"Fluxo '{flow_name}' não encontrado. "
                f"Disponíveis: {list(self._flow_outputs.keys())}"
            )

        tokens_list = self._flow_outputs[flow_name]
        if not tokens_list:
            return pd.DataFrame(columns=[
                "article_id", "title", "url", "tokens", "token_count"
            ])

        records = []

        for i, (article, tokens) in enumerate(zip(self._articles, tokens_list), 1):
            records.append({
                "article_id": i,
                "title": article.title,
                "url": article.url,
                "tokens": tokens,
                "token_count": len(tokens),
            })

        df = pd.DataFrame(records)
        logger.debug("[DataFrameExporter] '%s' -> %d linhas", flow_name, len(df))
        return df

    def to_dataframe_all(self) -> Dict[str, pd.DataFrame]:
        return {
            flow_name: self.to_dataframe(flow_name)
            for flow_name in self._flow_outputs.keys()
        }

    # ----------------------------------------------------------------
    # Comparação entre fluxos
    # ----------------------------------------------------------------

    def to_comparison_dataframe(self) -> pd.DataFrame:
        if "baseline" not in self._flow_outputs:
            raise RuntimeError("Fluxo 'baseline' não disponível para comparação.")

        baseline_tokens = self._flow_outputs["baseline"]
        flow_names = list(self._flow_outputs.keys())
        records = []

        for article_idx in range(len(baseline_tokens)):
            ref_tokens = baseline_tokens[article_idx]
            for token_pos in range(len(ref_tokens)):
                row = {
                    "article_id": article_idx + 1,
                    "original_position": token_pos,
                }
                for fname in flow_names:
                    tokens = self._flow_outputs[fname][article_idx]
                    row[fname] = tokens[token_pos] if token_pos < len(tokens) else None
                records.append(row)

        return pd.DataFrame(records)

    # ----------------------------------------------------------------
    # Resumo de vocabulário
    # ----------------------------------------------------------------

    def get_vocabulary_summary(self) -> pd.DataFrame:
        rows = []
        baseline_unique = None

        for flow_name, tokens_list in self._flow_outputs.items():
            all_tokens = [t for tokens in tokens_list for t in tokens]
            total = len(all_tokens)
            unique = len(set(all_tokens))

            if baseline_unique is None:
                baseline_unique = unique
            elif baseline_unique == 0:
                baseline_unique = 1

            compression = (
                round(1 - unique / baseline_unique, 4)
                if baseline_unique and baseline_unique > 0
                else 0.0
            )

            rows.append({
                "flow_name": flow_name,
                "total_tokens": total,
                "unique_tokens": unique,
                "type_token_ratio": round(unique / total, 4) if total else 0.0,
                "compression_ratio": compression,
            })

        return pd.DataFrame(rows)

    # ----------------------------------------------------------------
    # Métricas de profiling (placeholder)
    # ----------------------------------------------------------------

    def get_profiling_summary(self) -> pd.DataFrame:
        return pd.DataFrame(columns=[
            "phase", "total_ms", "mean_ms", "median_ms",
            "std_ms", "min_ms", "max_ms", "total_tokens", "num_articles",
        ])
