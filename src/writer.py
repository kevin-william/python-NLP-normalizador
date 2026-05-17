"""
Escrita de saída estruturada com pandas (Parquet/CSV).

Substitui a escrita em .txt plano por formatos que preservam metadados
(title, url) e são interoperáveis com ferramentas de análise de dados.

DataFrame de saída:
    ┌────────┬────────────────────────────────┬────────────────────────┐
    │ title  │ url                            │ tokens                 │
    ├────────┼────────────────────────────────┼────────────────────────┤
    │ "Cor"  │ "https://pt.wikipedia.org/..." │ ["luz", "espectro", …] │
    └────────┴────────────────────────────────┴────────────────────────┘
"""

import logging
from pathlib import Path
from typing import List

import pandas as pd

from src.parser import Article

logger = logging.getLogger(__name__)


class OutputWriter:
    @staticmethod
    def write_parquet(
        articles: List[Article],
        processed_tokens: List[List[str]],
        output_path: str,
    ) -> None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame({
            "title": [a.title for a in articles],
            "url": [a.url for a in articles],
            "tokens": processed_tokens,
        })
        df.to_parquet(out, index=False)
        logger.info("[OutputWriter] Parquet escrito: %s (%d linhas)", out, len(df))

    @staticmethod
    def write_csv(
        articles: List[Article],
        processed_tokens: List[List[str]],
        output_path: str,
    ) -> None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame({
            "title": [a.title for a in articles],
            "url": [a.url for a in articles],
            "tokens_str": [" ".join(tokens) for tokens in processed_tokens],
        })
        df.to_csv(out, index=False, encoding="utf-8")
        logger.info("[OutputWriter] CSV escrito: %s (%d linhas)", out, len(df))

    @staticmethod
    def read_parquet(path: str) -> pd.DataFrame:
        return pd.read_parquet(path)

    @staticmethod
    def write_txt_legacy(
        articles: List[Article],
        processed_tokens: List[List[str]],
        output_path: str,
    ) -> None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"{article.title} | {' '.join(tokens)}"
            for article, tokens in zip(articles, processed_tokens)
        ]
        with open(out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        logger.info("[OutputWriter] TXT legado escrito: %s (%d linhas)", out, len(lines))
