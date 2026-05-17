"""
Classe base abstrata para todos os fluxos NLP.

Contrato:
  - name        : identificador textual do fluxo.
  - output_file : caminho do arquivo de saída gerado pelo fluxo.
  - process()   : transforma uma lista de tokens normalizados.
  - run()       : orquestra process(), escrita em disco e logging.

Para criar um novo fluxo:
  1. Crie uma classe que herde de AbstractFlow em src/flows/.
  2. Defina name, output_file e implemente process().
  3. Registre a instância em main.py.
"""

import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Tuple, TYPE_CHECKING

from src.writer import OutputWriter

if TYPE_CHECKING:
    from src.parser import Article

logger = logging.getLogger(__name__)

# Tipo conveniente para artigos já normalizados
NormalizedArticle = Tuple["Article", List[str]]

# Frequência de log de progresso (a cada N artigos)
_LOG_EVERY = 100


class AbstractFlow(ABC):
    name: str = "abstract"
    output_file: str = "output/abstract.txt"

    # ------------------------------------------------------------------
    # Interface pública
    # ------------------------------------------------------------------

    @abstractmethod
    def process(self, tokens: List[str]) -> List[str]:
        """
        Aplica a transformação específica do fluxo sobre os tokens normalizados.

        Args:
            tokens: Tokens já submetidos a case folding e remoção de stopwords.

        Returns:
            Tokens transformados pelo fluxo.
        """

    def run(self, normalized_articles: List[NormalizedArticle]) -> List[List[str]]:
        """
        Executa o fluxo completo: processa todos os artigos e grava o arquivo de saída.

        Args:
            normalized_articles: Lista de tuplas (Article, tokens_normalizados).

        Returns:
            Lista de listas de tokens processados (uma sublista por artigo).
        """
        total = len(normalized_articles)
        logger.info("[%s] Iniciando fluxo — %d artigos.", self.name, total)
        start = time.time()

        all_processed: List[List[str]] = []
        total_tokens = 0
        first_article_logged = False

        for i, (article, tokens) in enumerate(normalized_articles, 1):
            processed = self.process(tokens)
            all_processed.append(processed)
            total_tokens += len(processed)

            if not first_article_logged and tokens:
                self._log_examples(tokens, processed)
                first_article_logged = True

            if i % _LOG_EVERY == 0:
                pct = i / total * 100
                logger.info("[%s] Progresso: %d/%d (%.1f%%)", self.name, i, total, pct)

        articles = [na[0] for na in normalized_articles]

        # Escrita estruturada (Parquet) — formato principal
        parquet_path = self.output_file.replace(".txt", ".parquet")
        OutputWriter.write_parquet(articles, all_processed, parquet_path)

        # Legado .txt — mantido para compatibilidade
        OutputWriter.write_txt_legacy(articles, all_processed, self.output_file)

        elapsed = time.time() - start
        logger.info(
            "[%s] Concluído — saída: '%s' (Parquet: '%s') | tokens totais: %d | tempo: %.2fs",
            self.name,
            self.output_file,
            parquet_path,
            total_tokens,
            elapsed,
        )
        return all_processed

    # ------------------------------------------------------------------
    # Auxiliares
    # ------------------------------------------------------------------

    def _log_examples(self, original: List[str], processed: List[str]) -> None:
        """Registra os primeiros 10 exemplos de transformação (nível DEBUG)."""
        pairs = list(zip(original[:10], processed[:10]))
        logger.debug("[%s] Exemplos token→resultado: %s", self.name, pairs)
