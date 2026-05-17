"""
Comparação lado a lado entre fluxos NLP com pandas.

Constrói um único DataFrame que mostra como cada fluxo transformou
os mesmos tokens, permitindo análise de qualidade das transformações.

DataFrame gerado:
    ┌────────────┬──────────────────┬──────────┬───────┬───────┬────────────┐
    │ article_id │ original_token   │ baseline │ stem  │ lemma │ lemma_stem │
    ├────────────┼──────────────────┼──────────┼───────┼───────┼────────────┤
    │ 1          │ "processamento"  │ "pro...  │ "pr.. │ "pro..│ "pr.."     │
    │ 1          │ "linguagem"      │ "ling..  │ "lin..│ "ling"│ "lin.."    │
    └────────────┴──────────────────┴──────────┴───────┴───────┴────────────┘
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class FlowComparator:
    def __init__(self) -> None:
        self._comparison_df: Optional[pd.DataFrame] = None

    # ----------------------------------------------------------------
    # Construção
    # ----------------------------------------------------------------

    def build(
        self,
        flow_outputs: Dict[str, List[List[str]]],
        article_titles: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        if not flow_outputs:
            raise ValueError("flow_outputs não pode ser vazio.")

        flow_names = list(flow_outputs.keys())
        lengths = {name: len(tokens) for name, tokens in flow_outputs.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"Fluxos têm número diferente de artigos: {lengths}"
            )

        num_articles = lengths[flow_names[0]]
        records = []

        for article_idx in range(num_articles):
            ref_tokens = flow_outputs[flow_names[0]][article_idx]
            for token_pos in range(len(ref_tokens)):
                row = {
                    "article_id": article_idx + 1,
                    "original_position": token_pos,
                }
                if article_titles and article_idx < len(article_titles):
                    row["title"] = article_titles[article_idx]
                for fname in flow_names:
                    tokens = flow_outputs[fname][article_idx]
                    row[fname] = tokens[token_pos] if token_pos < len(tokens) else None
                records.append(row)

        self._comparison_df = pd.DataFrame(records)
        logger.info(
            "[FlowComparator] DataFrame de comparação: %d linhas x %d colunas.",
            len(self._comparison_df),
            len(self._comparison_df.columns),
        )
        return self._comparison_df

    # ----------------------------------------------------------------
    # Métricas de comparação
    # ----------------------------------------------------------------

    def agreement_rate(self, flow_a: str, flow_b: str) -> float:
        self._check_built()
        total = len(self._comparison_df)
        matches = (self._comparison_df[flow_a] == self._comparison_df[flow_b]).sum()
        return round(matches / total, 4) if total > 0 else 0.0

    def token_change_counts(self, flow_name: str) -> pd.DataFrame:
        self._check_built()
        if "baseline" not in self._comparison_df.columns:
            raise KeyError("Coluna 'baseline' não encontrada no DataFrame.")
        total = len(self._comparison_df)
        altered = (self._comparison_df[flow_name] != self._comparison_df["baseline"]).sum()
        preserved = total - altered
        return pd.DataFrame({
            "status": ["altered", "preserved"],
            "count": [altered, preserved],
            "pct": [
                round(altered / total * 100, 2) if total > 0 else 0.0,
                round(preserved / total * 100, 2) if total > 0 else 0.0,
            ],
        })

    # ----------------------------------------------------------------
    # Exportação
    # ----------------------------------------------------------------

    def export(self, path: str) -> None:
        self._check_built()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self._comparison_df.to_csv(out, index=False, encoding="utf-8")
        logger.info("[FlowComparator] Comparação exportada: %s", out)

    # ----------------------------------------------------------------
    # Auxiliares
    # ----------------------------------------------------------------

    def _check_built(self) -> None:
        if self._comparison_df is None:
            raise RuntimeError("Chame build() antes de usar este método.")
