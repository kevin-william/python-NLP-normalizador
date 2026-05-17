"""
Fluxo 1 — Baseline.

Retorna os tokens já normalizados sem nenhuma transformação adicional.
Serve como linha de base para comparação com os demais fluxos.
"""

import logging
from typing import List

from src.flows.base_flow import AbstractFlow

logger = logging.getLogger(__name__)


class BaselineFlow(AbstractFlow):
    name = "baseline"
    output_file = "output/flow_baseline.txt"

    def process(self, tokens: List[str]) -> List[str]:
        return tokens
