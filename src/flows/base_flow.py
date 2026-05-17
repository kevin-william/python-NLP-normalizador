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

    def run(self, normalized_articles: List[NormalizedArticle]) -> None:
        """
        Executa o fluxo completo: processa todos os artigos e grava o arquivo de saída.

        Args:
            normalized_articles: Lista de tuplas (Article, tokens_normalizados).
        """
        total = len(normalized_articles)
        logger.info("[%s] Iniciando fluxo — %d artigos.", self.name, total)
        start = time.time()

        Path(self.output_file).parent.mkdir(parents=True, exist_ok=True)

        total_tokens = 0
        lines: List[str] = []
        first_article_logged = False

        for i, (article, tokens) in enumerate(normalized_articles, 1):
            processed = self.process(tokens)
            total_tokens += len(processed)
            lines.append(f"{article.title} | {' '.join(processed)}")

            # Log de exemplos apenas no primeiro artigo (nível DEBUG → arquivo)
            if not first_article_logged and tokens:
                self._log_examples(tokens, processed)
                first_article_logged = True

            if i % _LOG_EVERY == 0:
                pct = i / total * 100
                logger.info("[%s] Progresso: %d/%d (%.1f%%)", self.name, i, total, pct)

        with open(self.output_file, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))

        elapsed = time.time() - start
        logger.info(
            "[%s] Concluído — saída: '%s' | tokens totais: %d | tempo: %.2fs",
            self.name,
            self.output_file,
            total_tokens,
            elapsed,
        )

    # ------------------------------------------------------------------
    # Auxiliares
    # ------------------------------------------------------------------

    def _log_examples(self, original: List[str], processed: List[str]) -> None:
        """Registra os primeiros 10 exemplos de transformação (nível DEBUG)."""
        pairs = list(zip(original[:10], processed[:10]))
        logger.debug("[%s] Exemplos token→resultado: %s", self.name, pairs)
