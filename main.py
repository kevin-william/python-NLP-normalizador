"""
Ponto de entrada do NLP Normalizador.

Uso:
    python main.py

Configuração:
    - Arquivo fonte: artigos_wikipedia.txt (raiz do projeto)
    - Logs:          logs/nlp_pipeline.log  (DEBUG) + console (INFO)
    - Saídas:        output/flow_<nome>.txt  (um por fluxo)

Para adicionar um novo fluxo:
    1. Crie a classe em src/flows/ herdando de AbstractFlow.
    2. Instancie-a e adicione à lista `flows` abaixo.
"""

import logging
import sys
import time
from pathlib import Path

from src.flows.flow_baseline import BaselineFlow
from src.flows.flow_lemma_stem import LemmaStemFlow
from src.flows.flow_lemmatization import LemmatizationFlow
from src.flows.flow_stemming import StemmingFlow
from src.normalizer import Normalizer
from src.parser import ArticleParser
from src.pipeline import Pipeline

SOURCE_FILE = "artigos_wikipedia.txt"
LOG_FILE = "logs/nlp_pipeline.log"
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def setup_logging() -> None:
    Path("logs").mkdir(exist_ok=True)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT))

    root.addHandler(file_handler)
    root.addHandler(console_handler)


def main() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("NLP Normalizador — Iniciando")
    logger.info("=" * 60)
    start = time.time()

    # 1. Parser
    parser = ArticleParser(SOURCE_FILE)
    articles = parser.parse()

    if not articles:
        logger.error("Nenhum artigo encontrado em '%s'. Encerrando.", SOURCE_FILE)
        sys.exit(1)

    # 2. Normalizer (compartilhado entre todos os fluxos)
    normalizer = Normalizer()

    # 3. Fluxos registrados — adicione novos fluxos aqui
    flows = [
        BaselineFlow(),
        StemmingFlow(),
        LemmatizationFlow(),
        LemmaStemFlow(),
    ]

    # 4. Pipeline
    pipeline = Pipeline(flows)
    pipeline.run(articles, normalizer)

    elapsed = time.time() - start
    output_files = [f.output_file for f in flows]
    logger.info("=" * 60)
    logger.info("NLP Normalizador — Concluído em %.2fs", elapsed)
    logger.info("Arquivos gerados: %s", output_files)
    logger.info("Log completo em: %s", LOG_FILE)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
