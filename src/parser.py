"""
Parser de artigos da Wikipedia.

Lê o arquivo fonte e retorna uma lista de objetos Article, cada um
representando um documento NLP independente.

Formato esperado do arquivo:
    ===== ARTICLE START =====
    Title: <título>
    URL: <url>
    =========================
    <corpo do artigo>
    ===== ARTICLE END =====
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

import chardet

logger = logging.getLogger(__name__)

ARTICLE_START = "===== ARTICLE START ====="
ARTICLE_END = "===== ARTICLE END ====="
HEADER_SEPARATOR = "========================="


@dataclass
class Article:
    title: str
    url: str
    content: str


class ArticleParser:
    def __init__(self, filepath: str) -> None:
        self.filepath = Path(filepath)

    def _detect_encoding(self) -> str:
        """Detecta o encoding do arquivo lendo os primeiros 100 KB."""
        with open(self.filepath, "rb") as f:
            raw = f.read(100_000)
        result = chardet.detect(raw)
        encoding = result.get("encoding") or "utf-8"
        confidence = result.get("confidence", 0.0)
        logger.debug(
            "Encoding detectado: %s (confiança: %.1f%%)", encoding, confidence * 100
        )
        return encoding

    def parse(self) -> List[Article]:
        """
        Lê o arquivo e retorna a lista de artigos encontrados.

        Artigos sem o delimitador ARTICLE END são descartados silenciosamente.
        """
        logger.info("Abrindo arquivo: %s", self.filepath)
        encoding = self._detect_encoding()

        articles: List[Article] = []
        in_article = False
        in_body = False
        current_title = ""
        current_url = ""
        body_lines: List[str] = []

        with open(self.filepath, "r", encoding=encoding, errors="replace") as fh:
            for raw_line in fh:
                line = raw_line.rstrip("\n")

                if ARTICLE_START in line:
                    in_article = True
                    in_body = False
                    current_title = ""
                    current_url = ""
                    body_lines = []

                elif in_article and not in_body and line.startswith("Title:"):
                    current_title = line[len("Title:"):].strip()

                elif in_article and not in_body and line.startswith("URL:"):
                    current_url = line[len("URL:"):].strip()

                elif in_article and not in_body and line == HEADER_SEPARATOR:
                    in_body = True

                elif in_article and ARTICLE_END in line:
                    articles.append(
                        Article(
                            title=current_title,
                            url=current_url,
                            content=" ".join(body_lines).strip(),
                        )
                    )
                    in_article = False
                    in_body = False

                elif in_body:
                    body_lines.append(line)

        total = len(articles)
        logger.info("Artigos carregados: %d", total)
        if articles:
            logger.info("Primeiro artigo: '%s'", articles[0].title)
            logger.info("Último artigo:   '%s'", articles[-1].title)

        return articles
