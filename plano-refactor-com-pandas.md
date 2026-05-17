# Plano de Refatoração com Pandas — NLP Normalizador

## Visão Geral

Integrar **pandas** ao pipeline de normalização NLP para:

1. **Análise estatística** dos tokens (frequência, vocabulário, TF-IDF)
2. **Saída estruturada** (CSV/Parquet em vez de `.txt` plano)
3. **Comparação lado a lado** entre os 4 fluxos
4. **Normalização vetorizada** com `pandas.Series.str`
5. **Profiling de performance** com DataFrames

O pipeline atual processa **6.247 artigos** (7,67 milhões de tokens) em ~830s. A integração com pandas deve preservar 100% do comportamento atual e todos os testes existentes devem continuar passando.

---

## Pré-requisitos

### Novos pacotes em `requirements.txt`

```diff
 nltk>=3.8
 spacy>=3.7
 chardet>=5.0
 pytest>=7.4
 pytest-mock>=3.11
+pandas>=2.2
+pyarrow>=15.0        # opcional — suporte a Parquet; pandas >=2.2 já inclui dependência
```

Instalar:

```bash
pip install pandas>=2.2 pyarrow>=15.0
```

---

## Estrutura de Diretórios Final

```
python-NLP-normalizador/
├── artigos_wikipedia.txt
├── main.py
├── plan.md
├── plano-refactor-com-pandas.md   # este arquivo
├── requirements.txt
├── README.md                       # (será reescrito)
├── src/
│   ├── __init__.py
│   ├── parser.py
│   ├── normalizer.py               # [refatorado] normalização vetorizada + original
│   ├── pipeline.py                 # [refatorado] coleta métricas + delega escrita
│   ├── analyzer.py                 # [NOVO] análise estatística de tokens
│   ├── comparator.py               # [NOVO] comparação lado a lado entre fluxos
│   ├── profiler.py                 # [NOVO] profiling de performance com DataFrames
│   ├── writer.py                   # [NOVO] escrita estruturada CSV/Parquet
│   └── flows/
│       ├── __init__.py
│       ├── base_flow.py            # [refatorado] delega escrita para writer.py
│       ├── flow_baseline.py        # [sem alterações]
│       ├── flow_stemming.py        # [sem alterações]
│       ├── flow_lemmatization.py   # [sem alterações]
│       └── flow_lemma_stem.py      # [sem alterações]
├── output/
│   ├── flow_baseline.txt           # [mantido — compatibilidade]
│   ├── flow_stemming.txt
│   ├── flow_lemmatization.txt
│   ├── flow_lemma_stem.txt
│   ├── flow_baseline.parquet       # [NOVO]
│   ├── flow_stemming.parquet       # [NOVO]
│   ├── flow_lemmatization.parquet  # [NOVO]
│   ├── flow_lemma_stem.parquet     # [NOVO]
│   └── analysis/                   # [NOVO] diretório para CSVs de análise
│       ├── token_frequency.csv
│       ├── vocabulary_summary.csv
│       └── flow_comparison.csv
├── logs/
│   └── nlp_pipeline.log
└── tests/
    ├── __init__.py
    ├── conftest.py                 # [refatorado] fixture pandas DataFrame sintético
    ├── test_parser.py              # [sem alterações]
    ├── test_normalizer.py          # [adicionados] testes de normalize_batch
    ├── test_flows.py               # [adicionados] testes de saída estruturada
    ├── test_analyzer.py            # [NOVO]
    ├── test_comparator.py          # [NOVO]
    ├── test_profiler.py            # [NOVO]
    └── test_writer.py              # [NOVO]
```

---

## Passo a Passo de Implementação

---

### Passo 1 — Análise Estatística de Tokens (`src/analyzer.py`)

**Objetivo:** construir `DataFrame` com todos os tokens processados e extrair métricas quantitativas.

#### 1.1 — Classe `TokenAnalyzer`

```python
# src/analyzer.py

import pandas as pd
import logging
from pathlib import Path
from typing import List, Dict, Optional

from src.flows.base_flow import NormalizedArticle

logger = logging.getLogger(__name__)


class TokenAnalyzer:
    """
    Analisa tokens de cada fluxo e produz métricas agregadas.

    DataFrame interno (um por fluxo):
        ┌────────────┬───────────┬───────────────┬──────────────┐
        │ article_id │ title     │ token_position │ token        │
        ├────────────┼───────────┼───────────────┼──────────────┤
        │ 1          │ "Cor"     │ 0             │ "luz"        │
        │ 1          │ "Cor"     │ 1             │ "espectro"   │
        │ 2          │ "Física"  │ 0             │ "átomo"      │
        │ ...        │ ...       │ ...           │ ...          │
        └────────────┴───────────┴───────────────┴──────────────┘
    """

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
        """
        Constrói um DataFrame com todos os tokens de um fluxo.

        Args:
            normalized_articles: Lista de (Article, tokens_normalizados).
            processed_tokens:     Lista de listas de tokens pós-processamento
                                  do fluxo (mesmo índice que normalized_articles).
            flow_name:            Nome do fluxo (ex: 'stemming').
        """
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
        """Tamanho do vocabulário (tokens únicos) de um fluxo."""
        if flow_name not in self._dataframes:
            raise KeyError(f"Fluxo '{flow_name}' não foi coletado.")
        return self._dataframes[flow_name]["token"].nunique()

    def total_tokens(self, flow_name: str) -> int:
        """Total de tokens em um fluxo."""
        return len(self._dataframes[flow_name])

    def token_frequency(self, flow_name: str, n: int = 20) -> pd.DataFrame:
        """
        Top-N tokens mais frequentes de um fluxo.

        Returns:
            DataFrame com colunas: token, count, pct
        """
        df = self._dataframes[flow_name]
        counts = (
            df["token"]
            .value_counts()
            .head(n)
            .reset_index()
        )
        counts.columns = ["token", "count"]
        counts["pct"] = (counts["count"] / len(df) * 100).round(2)
        return counts

    def vocabulary_summary(self) -> pd.DataFrame:
        """
        Resumo comparativo do vocabulário de todos os fluxos.

        Returns:
            DataFrame com colunas: flow_name, total_tokens, unique_tokens,
                                   type_token_ratio, compression_ratio
        """
        rows = []
        baseline_total = self.total_tokens("baseline")
        baseline_unique = self.vocabulary_size("baseline")

        for name in self._dataframes:
            total = self.total_tokens(name)
            unique = self.vocabulary_size(name)
            rows.append({
                "flow_name": name,
                "total_tokens": total,
                "unique_tokens": unique,
                "type_token_ratio": round(unique / total, 4) if total else 0.0,
                "compression_ratio": round(1 - unique / baseline_unique, 4)
                if baseline_unique else 0.0,
            })
        return pd.DataFrame(rows)

    def tokens_per_article_stats(self, flow_name: str) -> pd.Series:
        """
        Estatísticas descritivas de tokens por artigo em um fluxo.

        Returns:
            Series com: count, mean, std, min, 25%, 50%, 75%, max
        """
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
        """Exporta tabela de frequência completa para CSV."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        freq = (
            self._dataframes[flow_name]["token"]
            .value_counts()
            .reset_index()
        )
        freq.columns = ["token", "count"]
        freq["pct"] = (freq["count"] / len(self._dataframes[flow_name]) * 100).round(2)
        freq.to_csv(out, index=False, encoding="utf-8")
        logger.info("[TokenAnalyzer] Frequência exportada: %s", out)

    def export_vocabulary_summary(self, path: str) -> None:
        """Exporta resumo de vocabulário para CSV."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.vocabulary_summary().to_csv(out, index=False, encoding="utf-8")
        logger.info("[TokenAnalyzer] Resumo de vocabulário exportado: %s", out)
```

#### 1.2 — Integração em `src/pipeline.py`

No método `Pipeline.run()`, após cada fluxo executar `flow.run()`, o pipeline coleta os tokens processados e alimenta o `TokenAnalyzer`. Para isso, o `AbstractFlow.run()` precisa expor os tokens processados (atualmente ele apenas escreve em disco).

**Alternativa A (mínimo acoplamento):** o `AbstractFlow.run()` retorna `List[List[str]]` (os tokens processados de cada artigo) em vez de `None`.

**Alternativa B (zero impacto em AbstractFlow):** o `Pipeline` coleta chamando `flow.process()` diretamente, mas isso reprocessaria cada artigo. **Não recomendado.**

**Decisão: Alternativa A.**

Mudança em `src/flows/base_flow.py`:

```diff
-    def run(self, normalized_articles: List[NormalizedArticle]) -> None:
+    def run(self, normalized_articles: List[NormalizedArticle]) -> List[List[str]]:
```

No final do método, adicionar:

```python
        return all_processed  # lista de listas de tokens processados
```

E no corpo, acumular em uma variável `all_processed: List[List[str]] = []` que recebe `processed` a cada iteração.

Integração em `src/pipeline.py`, método `run()`:

```python
from src.analyzer import TokenAnalyzer

# No final do run():
analyzer = TokenAnalyzer()
for flow in self.flows:
    processed_tokens = flow.run(normalized)  # agora retorna List[List[str]]
    analyzer.collect_flow_tokens(normalized, processed_tokens, flow.name)

# Exporta análises
analyzer.export_token_frequency("baseline", "output/analysis/token_frequency_baseline.csv")
# ... para cada fluxo
analyzer.export_vocabulary_summary("output/analysis/vocabulary_summary.csv")
```

#### 1.3 — Novos métodos em `main.py`

Após `pipeline.run()`, importar e usar `TokenAnalyzer` opcionalmente. Pode ser controlado por uma flag ou executado sempre (o overhead é baixo — apenas construção de DataFrame em memória).

---

#### 1.4 — Testes (`tests/test_analyzer.py`)

| # | Teste | Regra de negócio validada |
|---|-------|--------------------------|
| 1 | `test_collect_flow_tokens_creates_dataframe` | `collect_flow_tokens()` popula `self._dataframes[flow_name]` com um DataFrame não vazio |
| 2 | `test_dataframe_columns` | O DataFrame tem exatamente as colunas: `article_id`, `title`, `token_position`, `token` |
| 3 | `test_vocabulary_size_correct` | Dado tokens conhecidos, `vocabulary_size()` retorna o número de tokens únicos |
| 4 | `test_total_tokens_correct` | `total_tokens()` retorna a soma de tokens de todos os artigos |
| 5 | `test_token_frequency_top_n` | `token_frequency(n=3)` retorna exatamente 3 linhas, ordenadas por count decrescente |
| 6 | `test_token_frequency_pct_sums_to_100` | A coluna `pct` do top-N não deve exceder 100 (soma parcial) |
| 7 | `test_vocabulary_summary_has_all_flows` | `vocabulary_summary()` tem uma linha por fluxo coletado |
| 8 | `test_type_token_ratio_between_0_and_1` | `type_token_ratio` está no intervalo [0, 1] |
| 9 | `test_tokens_per_article_stats_describe` | `tokens_per_article_stats()` retorna Series com índices `count`, `mean`, `std`, `min`, `max` |
| 10 | `test_export_token_frequency_creates_file` | `export_token_frequency()` cria arquivo CSV no caminho especificado |
| 11 | `test_export_vocabulary_summary_creates_file` | `export_vocabulary_summary()` cria arquivo CSV |
| 12 | `test_uncollected_flow_raises_keyerror` | Acessar fluxo não coletado lança `KeyError` |
| 13 | `test_empty_flow_collects_empty_dataframe` | Fluxo com 0 tokens gera DataFrame vazio (0 linhas) |
| 14 | `test_multi_article_token_position_monotonic` | `token_position` reinicia em 0 para cada artigo |

**Fixture sugerida:** `sample_normalized_articles` — 3 artigos sintéticos com tokens conhecidos, permitindo verificar cada métrica com valores esperados.

---

### Passo 2 — Saída Estruturada (`src/writer.py` + refactor `base_flow.py`)

**Objetivo:** substituir a escrita em `.txt` plano por saída em Parquet (ou CSV como fallback), preservando metadados (`title`, `url`) que hoje são perdidos.

#### 2.1 — Classe `OutputWriter` (`src/writer.py`)

```python
# src/writer.py

import pandas as pd
import logging
from pathlib import Path
from typing import List, Optional

from src.parser import Article

logger = logging.getLogger(__name__)


class OutputWriter:
    """
    Escreve artigos processados em formato estruturado (Parquet/CSV).

    DataFrame de saída:
        ┌────────┬─────────────────────────────────┬──────────────────────────┐
        │ title  │ url                             │ tokens                   │
        ├────────┼─────────────────────────────────┼──────────────────────────┤
        │ "Cor"  │ "https://pt.wikipedia.org/..."  │ ["luz", "espectro", ...] │
        │ ...    │ ...                             │ ...                      │
        └────────┴─────────────────────────────────┴──────────────────────────┘
    """

    @staticmethod
    def write_parquet(
        articles: List[Article],
        processed_tokens: List[List[str]],
        output_path: str,
    ) -> None:
        """
        Escreve os artigos processados em Parquet.

        Args:
            articles:         Lista de Article originais.
            processed_tokens: Lista de listas de tokens pós-fluxo.
            output_path:      Caminho do arquivo .parquet.
        """
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame({
            "title": [a.title for a in articles],
            "url": [a.url for a in articles],
            "tokens": [tokens for tokens in processed_tokens],
        })
        df.to_parquet(out, index=False)
        logger.info("[OutputWriter] Parquet escrito: %s (%d linhas)", out, len(df))

    @staticmethod
    def write_csv(
        articles: List[Article],
        processed_tokens: List[List[str]],
        output_path: str,
    ) -> None:
        """
        Escreve os artigos processados em CSV (fallback / compatibilidade).

        Cada linha = title, url, tokens separados por espaço.
        """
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
        """Lê um arquivo Parquet gerado pelo writer e retorna DataFrame."""
        return pd.read_parquet(path)

    @staticmethod
    def write_txt_legacy(
        articles: List[Article],
        processed_tokens: List[List[str]],
        output_path: str,
    ) -> None:
        """
        Formato legado txt (compatibilidade): 'title | token1 token2 ...'
        """
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"{article.title} | {' '.join(tokens)}"
            for article, tokens in zip(articles, processed_tokens)
        ]
        with open(out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        logger.info("[OutputWriter] TXT legado escrito: %s (%d linhas)", out, len(lines))
```

#### 2.2 — Refactor `AbstractFlow.run()`

O método `run()` atualmente escreve o arquivo `.txt` internamente (linhas 65-94 de `base_flow.py`). Com o `OutputWriter`, a escrita é delegada:

```python
# base_flow.py — método run() refatorado

from src.writer import OutputWriter

def run(self, normalized_articles: List[NormalizedArticle]) -> List[List[str]]:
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

    # Escrita estruturada (Parquet) — formato principal
    articles = [na[0] for na in normalized_articles]
    parquet_path = self.output_file.replace(".txt", ".parquet")
    OutputWriter.write_parquet(articles, all_processed, parquet_path)

    # Legado .txt — mantido para compatibilidade
    OutputWriter.write_txt_legacy(articles, all_processed, self.output_file)

    elapsed = time.time() - start
    logger.info(
        "[%s] Concluído — saída: '%s' (Parquet: '%s') | tokens: %d | tempo: %.2fs",
        self.name, self.output_file, parquet_path, total_tokens, elapsed,
    )
    return all_processed
```

**IMPORTANTE:** `self.output_file` continua apontando para `.txt` (ex: `output/flow_baseline.txt`). O `OutputWriter` deriva o `.parquet` substituindo a extensão. Isso preserva compatibilidade com código que referencia `flow.output_file`.

---

#### 2.3 — Testes (`tests/test_writer.py`)

| # | Teste | Regra de negócio validada |
|---|-------|--------------------------|
| 1 | `test_write_parquet_creates_file` | `write_parquet()` cria arquivo `.parquet` |
| 2 | `test_write_parquet_correct_columns` | Parquet tem colunas: `title`, `url`, `tokens` |
| 3 | `test_write_parquet_row_count` | DataFrame tem 1 linha por artigo |
| 4 | `test_write_parquet_tokens_are_list` | A coluna `tokens` contém listas de strings |
| 5 | `test_read_parquet_roundtrip` | `read_parquet(write_parquet(...))` preserva dados |
| 6 | `test_write_csv_creates_file` | `write_csv()` cria arquivo `.csv` |
| 7 | `test_write_csv_tokens_str_format` | Coluna `tokens_str` contém strings com tokens separados por espaço |
| 8 | `test_write_txt_legacy_format` | Formato `title \| tokens` é preservado |
| 9 | `test_write_txt_legacy_line_count` | Arquivo `.txt` tem 1 linha por artigo |
| 10 | `test_empty_articles_writes_empty_files` | 0 artigos → arquivos criados com 0 linhas de dados |
| 11 | `test_output_directory_created` | Diretório `output/` é criado se não existir |
| 12 | `test_custom_output_path` | Caminho arbitrário funciona (ex: `tmp_path/test.parquet`) |

---

### Passo 3 — Comparação Entre Fluxos (`src/comparator.py`)

**Objetivo:** construir um único `DataFrame` que mostre como cada fluxo transformou os mesmos tokens, permitindo análise de qualidade das transformações NLP.

#### 3.1 — Classe `FlowComparator`

```python
# src/comparator.py

import pandas as pd
import logging
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class FlowComparator:
    """
    Compara lado a lado a saída de múltiplos fluxos NLP.

    DataFrame gerado:
        ┌────────────┬──────────────────┬──────────┬───────┬───────┬────────────┐
        │ article_id │ original_token   │ baseline │ stem  │ lemma │ lemma_stem │
        ├────────────┼──────────────────┼──────────┼───────┼───────┼────────────┤
        │ 1          │ "processamento"  │ "pro... │ "pr.. │ "pro..│ "pr.."     │
        │ 1          │ "linguagem"      │ "ling.. │ "lin..│ "ling"│ "lin.."    │
        │ 2          │ "física"         │ "física"│ "fís..│ "físi"│ "fís.."    │
        │ ...        │ ...              │ ...     │ ...   │ ...   │ ...        │
        └────────────┴──────────────────┴──────────┴───────┴───────┴────────────┘

    Cada fluxo é representado como coluna no mesmo DataFrame, alinhado
    por article_id + posição original do token.
    """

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
        """
        Constrói o DataFrame de comparação.

        Args:
            flow_outputs: Dicionário {nome_fluxo: listas_de_tokens_por_artigo}.
                          Todas as listas devem ter o mesmo número de artigos.
            article_titles: Lista opcional com títulos dos artigos.

        Returns:
            DataFrame com colunas: article_id, title (opcional), original_position,
                                   e uma coluna por fluxo.

        Raises:
            ValueError: Se fluxos têm número diferente de artigos.
        """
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
            # Usa o primeiro fluxo como referência para a ordem dos tokens originais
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
            len(self._comparison_df), len(self._comparison_df.columns),
        )
        return self._comparison_df

    # ----------------------------------------------------------------
    # Métricas de comparação
    # ----------------------------------------------------------------

    def agreement_rate(self, flow_a: str, flow_b: str) -> float:
        """
        Taxa de concordância entre dois fluxos.

        Percentual de tokens onde flow_a e flow_b produziram resultados idênticos.
        """
        if self._comparison_df is None:
            raise RuntimeError("Chame build() antes de agreement_rate().")
        total = len(self._comparison_df)
        matches = (self._comparison_df[flow_a] == self._comparison_df[flow_b]).sum()
        return round(matches / total, 4) if total > 0 else 0.0

    def token_change_counts(self, flow_name: str) -> pd.DataFrame:
        """
        Conta tokens alterados vs. preservados por um fluxo em relação ao baseline.

        Returns:
            DataFrame com colunas: status (altered/preserved), count, pct
        """
        if self._comparison_df is None:
            raise RuntimeError("Chame build() antes de token_change_counts().")
        if "baseline" not in self._comparison_df.columns:
            raise KeyError("Coluna 'baseline' não encontrada no DataFrame.")
        total = len(self._comparison_df)
        altered = (self._comparison_df[flow_name] != self._comparison_df["baseline"]).sum()
        preserved = total - altered
        return pd.DataFrame({
            "status": ["altered", "preserved"],
            "count": [altered, preserved],
            "pct": [
                round(altered / total * 100, 2),
                round(preserved / total * 100, 2),
            ],
        })

    # ----------------------------------------------------------------
    # Exportação
    # ----------------------------------------------------------------

    def export(self, path: str) -> None:
        """Exporta DataFrame de comparação para CSV."""
        if self._comparison_df is None:
            raise RuntimeError("Chame build() antes de export().")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self._comparison_df.to_csv(out, index=False, encoding="utf-8")
        logger.info("[FlowComparator] Comparação exportada: %s", out)
```

#### 3.2 — Integração em `main.py`

```python
from src.comparator import FlowComparator

# Após pipeline.run():
flow_outputs = {
    flow.name: processed_tokens  # acumulado durante o run
    for flow, processed_tokens in zip(flows, all_processed_list)
}
titles = [a[0].title for a in normalized_articles]  # precisa expor de pipeline

comparator = FlowComparator()
comparator.build(flow_outputs, article_titles=titles)

# Métricas de comparação
for flow_name in ["stemming", "lemmatization", "lemma_stem"]:
    rate = comparator.agreement_rate("baseline", flow_name)
    logger.info("Concordância baseline vs %s: %.2f%%", flow_name, rate * 100)

comparator.export("output/analysis/flow_comparison.csv")
```

---

#### 3.3 — Testes (`tests/test_comparator.py`)

| # | Teste | Regra de negócio validada |
|---|-------|--------------------------|
| 1 | `test_build_creates_dataframe` | `build()` retorna um DataFrame não vazio |
| 2 | `test_build_correct_columns` | DataFrame tem colunas `article_id`, `original_position`, e uma por fluxo |
| 3 | `test_build_correct_row_count` | Número de linhas = soma de tokens do primeiro fluxo |
| 4 | `test_build_with_titles` | Coluna `title` aparece quando `article_titles` é passado |
| 5 | `test_build_empty_raises_valueerror` | `flow_outputs={}` lança `ValueError` |
| 6 | `test_build_mismatched_article_counts_raises` | Fluxos com nº diferente de artigos lança `ValueError` |
| 7 | `test_agreement_rate_identical_flows_returns_1` | Dois fluxos idênticos → `agreement_rate()` = 1.0 |
| 8 | `test_agreement_rate_different_flows_returns_less_than_1` | Fluxos diferentes → `agreement_rate()` < 1.0 |
| 9 | `test_agreement_rate_before_build_raises` | Chamar `agreement_rate()` sem `build()` lança `RuntimeError` |
| 10 | `test_token_change_counts_sum_equals_total` | `altered + preserved = total` |
| 11 | `test_token_change_counts_pct_sums_to_100` | `altered.pct + preserved.pct ≈ 100.0` |
| 12 | `test_export_creates_csv` | `export()` cria arquivo CSV |
| 13 | `test_export_before_build_raises` | `export()` sem `build()` lança `RuntimeError` |

---

### Passo 4 — Normalização Vetorizada (`src/normalizer.py` + refactor)

**Objetivo:** adicionar um método `normalize_batch()` que processa múltiplos textos de uma vez usando `pandas.Series.str`, mantendo `normalize()` original inalterado.

#### 4.1 — Novo método `normalize_batch()` em `src/normalizer.py`

```python
import pandas as pd

def normalize_batch(self, texts: List[str]) -> List[List[str]]:
    """
    Normaliza múltiplos textos de uma vez usando operações vetorizadas pandas.

    Args:
        texts: Lista de textos brutos a normalizar.

    Returns:
        Lista de listas de tokens, mesmo formato que [normalize(t) for t in texts].
    """
    if not texts:
        return []

    series = pd.Series(texts, dtype="string")

    # 1. Case folding
    series = series.str.lower()

    # 2. Remove pontuação e caracteres especiais
    series = series.str.replace(r"[^\w\s]", " ", regex=True)
    series = series.str.replace("_", " ", regex=False)
    series = series.str.replace(r"\s+", " ", regex=True).str.strip()

    # 3. Tokenização
    all_tokens = series.str.split()

    # 4. Remove stopwords
    stopwords = self._stopwords
    result = [
        [t for t in tokens if t not in stopwords]
        for tokens in all_tokens
    ]

    logger.debug("normalize_batch: %d textos processados.", len(texts))
    return result
```

#### 4.2 — Integração opcional em `Pipeline.run()`

O loop `for i, article in enumerate(articles)` em `pipeline.py:44-51` pode ser substituído por `normalize_batch()` para processar todos os artigos de uma vez:

```python
# pipeline.py — método run() refatorado
texts = [a.content for a in articles]
all_tokens = normalizer.normalize_batch(texts)
normalized = [(article, tokens) for article, tokens in zip(articles, all_tokens)]
```

**IMPORTANTE:** O método `normalize()` original deve ser mantido para compatibilidade com:
- Uso individual (ex: interface interativa)
- Testes existentes
- Cenários onde processamento em lote não é desejado

A decisão de usar `normalize_batch` no pipeline deve ser configurável (ex: parâmetro `use_batch=True` no construtor de `Pipeline`).

---

#### 4.3 — Testes (`tests/test_normalizer.py` — adições)

| # | Teste | Regra de negócio validada |
|---|-------|--------------------------|
| 1 | `test_normalize_batch_same_as_individual` | `normalize_batch(texts)` produz os mesmos tokens que `[normalize(t) for t in texts]` |
| 2 | `test_normalize_batch_empty_input` | `normalize_batch([])` retorna `[]` |
| 3 | `test_normalize_batch_single_text` | Lista com 1 texto funciona corretamente |
| 4 | `test_normalize_batch_stopwords_removed` | Stopwords são removidas em todos os textos do batch |
| 5 | `test_normalize_batch_case_folding` | Todos os tokens estão em minúsculas |
| 6 | `test_normalize_batch_punctuation_removed` | Nenhum token contém pontuação |
| 7 | `test_normalize_batch_output_is_list_of_lists` | Tipo de retorno é `List[List[str]]` |
| 8 | `test_normalize_batch_length_matches_input` | `len(normalize_batch(texts)) == len(texts)` |
| 9 | `test_normalize_batch_with_numbers` | Tokens numéricos são preservados |
| 10 | `test_normalize_batch_large_input` | 1000 textos são processados sem erro e sem degradação de precisão |

---

### Passo 5 — Profiling de Performance com DataFrames (`src/profiler.py`)

**Objetivo:** substituir logs textuais de timing por `DataFrame` que permite análise granular de performance por artigo e por fluxo.

#### 5.1 — Classe `Profiler`

```python
# src/profiler.py

import time
import pandas as pd
import logging
from pathlib import Path
from typing import List, Dict, Optional
from contextlib import contextmanager

logger = logging.getLogger(__name__)


class Profiler:
    """
    Coleta métricas de performance durante a execução do pipeline.

    DataFrame de métricas (um por fluxo / etapa):
        ┌────────────┬──────────┬────────────┬──────────────┬────────────┬──────────────┐
        │ article_id │ phase    │ start_time │ elapsed_ms   │ token_cnt  │ tokens_after │
        ├────────────┼──────────┼────────────┼──────────────┼────────────┼──────────────┤
        │ 1          │ norm     │ 1.68e9     │ 0.45         │ 150        │ 98           │
        │ 1          │ baseline │ 1.68e9     │ 0.01         │ 98         │ 98           │
        │ 1          │ stemming │ 1.68e9     │ 0.12         │ 98         │ 98           │
        │ 2          │ norm     │ ...        │ ...          │ ...        │ ...          │
        │ ...        │ ...      │ ...        │ ...          │ ...        │ ...          │
        └────────────┴──────────┴────────────┴──────────────┴────────────┴──────────────┘
    """

    def __init__(self) -> None:
        self._records: List[Dict] = []
        self._phase_start: Dict[str, float] = {}

    # ----------------------------------------------------------------
    # Coleta
    # ----------------------------------------------------------------

    def start_phase(self, phase: str) -> None:
        """Marca o início de uma fase do pipeline."""
        self._phase_start[phase] = time.time()

    def record_article(
        self,
        phase: str,
        article_id: int,
        before_count: int,
        after_count: int,
        elapsed_ms: Optional[float] = None,
    ) -> None:
        """
        Registra métricas de processamento de um artigo.

        Args:
            phase:        Nome da fase (ex: 'norm', 'baseline', 'stemming').
            article_id:   Índice do artigo (1-based).
            before_count: Número de tokens antes do processamento.
            after_count:  Número de tokens após o processamento.
            elapsed_ms:   Tempo gasto (ms). Se None, calculado automaticamente
                          a partir de start_phase.
        """
        ts = time.time()
        elapsed = (
            elapsed_ms
            if elapsed_ms is not None
            else (ts - self._phase_start.get(phase, ts)) * 1000
        )
        self._records.append({
            "article_id": article_id,
            "phase": phase,
            "timestamp": ts,
            "elapsed_ms": round(elapsed, 4),
            "tokens_before": before_count,
            "tokens_after": after_count,
        })

    # ----------------------------------------------------------------
    # Análise
    # ----------------------------------------------------------------

    @property
    def dataframe(self) -> pd.DataFrame:
        """Retorna o DataFrame completo de métricas."""
        if not self._records:
            return pd.DataFrame(columns=[
                "article_id", "phase", "timestamp", "elapsed_ms",
                "tokens_before", "tokens_after",
            ])
        return pd.DataFrame(self._records)

    def phase_summary(self) -> pd.DataFrame:
        """
        Resumo agregado por fase.

        Returns:
            DataFrame com colunas: phase, total_ms, mean_ms, median_ms,
                                   std_ms, min_ms, max_ms, total_tokens
        """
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
        """
        Top-N artigos mais lentos em uma fase.

        Args:
            phase: Nome da fase.
            n:     Número de artigos a retornar.

        Returns:
            DataFrame ordenado por elapsed_ms decrescente.
        """
        df = self.dataframe
        if df.empty:
            return pd.DataFrame()
        return (
            df[df["phase"] == phase]
            .nlargest(n, "elapsed_ms")
            .reset_index(drop=True)
        )

    def tokens_per_second(self, phase: str) -> float:
        """
        Calcula tokens por segundo em uma fase.

        Returns:
            Tokens processados / segundo total.
        """
        summary = self.phase_summary()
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
        """
        Exporta DataFrame completo e resumo para CSV.

        Args:
            data_path:    Caminho para CSV de dados brutos.
            summary_path: Caminho para CSV de resumo.
        """
        for path in [data_path, summary_path]:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.dataframe.to_csv(data_path, index=False, encoding="utf-8")
        self.phase_summary().to_csv(summary_path, index=False, encoding="utf-8")
        logger.info(
            "[Profiler] Métricas exportadas: %s, %s", data_path, summary_path
        )
```

#### 5.2 — Integração em `Pipeline.run()` e `AbstractFlow.run()`

**Pipeline:**

```python
# pipeline.py — método run() refatorado
from src.profiler import Profiler

def run(self, articles, normalizer, profiler=None):
    profiler = profiler or Profiler()

    profiler.start_phase("norm")
    for i, article in enumerate(articles, 1):
        t0 = time.time()
        tokens = normalizer.normalize(article.content)
        elapsed = (time.time() - t0) * 1000
        profiler.record_article("norm", i, 0, len(tokens), elapsed_ms=elapsed)
        ...

    for flow in self.flows:
        profiler.start_phase(flow.name)
        flow.run(normalized, profiler=profiler)
```

**AbstractFlow:**

```python
def run(self, normalized_articles, profiler=None):
    ...
    for i, (article, tokens) in enumerate(normalized_articles, 1):
        t0 = time.time()
        processed = self.process(tokens)
        elapsed = (time.time() - t0) * 1000
        if profiler:
            profiler.record_article(self.name, i, len(tokens), len(processed), elapsed_ms=elapsed)
        ...
```

---

#### 5.3 — Testes (`tests/test_profiler.py`)

| # | Teste | Regra de negócio validada |
|---|-------|--------------------------|
| 1 | `test_dataframe_empty_on_init` | `Profiler().dataframe` retorna DataFrame vazio com as colunas corretas |
| 2 | `test_record_article_adds_row` | `record_article()` adiciona uma linha ao DataFrame |
| 3 | `test_record_article_correct_fields` | Linha registrada tem `article_id`, `phase`, `elapsed_ms`, `tokens_before`, `tokens_after` |
| 4 | `test_multiple_articles_across_phases` | Vários artigos em várias fases produzem DataFrame com o número certo de linhas |
| 5 | `test_phase_summary_has_one_row_per_phase` | `phase_summary()` tem 1 linha por fase única |
| 6 | `test_phase_summary_total_ms_matches_sum` | `total_ms` = soma dos `elapsed_ms` da fase |
| 7 | `test_phase_summary_stats_are_valid` | `mean_ms`, `median_ms`, `min_ms`, `max_ms` são coerentes |
| 8 | `test_slowest_articles_returns_n_rows` | `slowest_articles(phase, n=5)` retorna ≤ 5 linhas, ordenadas por `elapsed_ms` dec |
| 9 | `test_slowest_articles_empty_phase` | Fase sem registros retorna DataFrame vazio |
| 10 | `test_tokens_per_second_positive` | `tokens_per_second()` > 0 para fase com dados |
| 11 | `test_export_creates_files` | `export()` cria ambos os CSVs |
| 12 | `test_export_empty_profiler` | `export()` com profiler vazio cria arquivos com cabeçalhos apenas |

---

## Plano para Reescrever o `README.md`

### Seções do novo README

| # | Seção | Conteúdo |
|---|-------|---------|
| 1 | **Título e descrição** | Manter o existente + mencionar integração com pandas para análise estatística |
| 2 | **Requisitos** | Python >= 3.10, dependências (atualizadas com pandas, pyarrow), recursos NLTK e spaCy |
| 3 | **Instalação** | Manter o existente + adicionar `pip install pandas pyarrow` |
| 4 | **Como Executar** | `python main.py` (sem alterações) |
| 5 | **Fluxos de Processamento** | Tabela existente + nova coluna "Formato de saída" indicando `.txt` + `.parquet` |
| 6 | **Estrutura de Diretórios** | Atualizada com novos arquivos (`analyzer.py`, `comparator.py`, `profiler.py`, `writer.py`, `output/analysis/`) |
| 7 | **Análise de Dados com Pandas** | **NOVA SEÇÃO** descrevendo as 5 funcionalidades de pandas com exemplos de uso |
| 8 | **Logging** | Manter existente |
| 9 | **Como Adicionar um Novo Fluxo** | Manter existente |
| 10 | **Testes** | Atualizar com novos módulos de teste |
| 11 | **Notas sobre Encoding** | Manter existente |
| 12 | **Saídas Estruturadas** | **NOVA SEÇÃO** explicando o formato Parquet, como ler com pandas, e a retrocompatibilidade com `.txt` |

### Esboço da seção 7 — Análise de Dados com Pandas

```markdown
## Análise de Dados com Pandas

O projeto gera automaticamente análises estatísticas em `output/analysis/`:

### Arquivos gerados

| Arquivo | Conteúdo |
|---------|---------|
| `token_frequency_<fluxo>.csv` | Frequência de tokens por fluxo |
| `vocabulary_summary.csv` | Comparativo de vocabulário entre fluxos |
| `flow_comparison.csv` | Tabela lado a lado: como cada fluxo transforma cada token |
| `profiling_data.csv` | Métricas de performance por artigo |
| `profiling_summary.csv` | Resumo agregado de performance por fase |

### Como carregar

```python
import pandas as pd

df = pd.read_parquet("output/flow_baseline.parquet")
print(df.head())

freq = pd.read_csv("output/analysis/vocabulary_summary.csv")
print(freq)
```
```

---

## Ordem de Implementação Sugerida

```
1. requirements.txt                   # adicionar pandas, pyarrow
2. src/writer.py                      + tests/test_writer.py
3. Refactor src/flows/base_flow.py    # retornar List[List[str]], delegar escrita
4. src/analyzer.py                    + tests/test_analyzer.py
5. src/comparator.py                  + tests/test_comparator.py
6. Refactor src/normalizer.py         # adicionar normalize_batch()
7. src/profiler.py                    + tests/test_profiler.py
8. Refactor src/pipeline.py           # integrar analyzer, comparator, profiler
9. Refactor main.py                   # integrar análise e profiling
10. Refactor tests/conftest.py        # fixtures pandas, se necessário
11. Atualizar tests/test_normalizer.py # testes de normalize_batch
12. Atualizar tests/test_flows.py     # testes de saída estruturada
13. README.md                         # reescrever
14. Rodar pytest                      # validar que todos os testes passam
15. Rodar python main.py              # validação de integração completa
```

---

## Critérios de Aceitação (Checklist)

- [ ] Todos os testes existentes (`pytest tests/ -v`) continuam passando sem alterações nos asserts originais
- [ ] Novos módulos (`writer`, `analyzer`, `comparator`, `profiler`) têm cobertura de testes >= 90%
- [ ] `normalize_batch()` produz tokens idênticos a `normalize()` para os mesmos textos
- [ ] Arquivos `.parquet` são gerados junto com `.txt` para cada fluxo
- [ ] `output/analysis/` contém todos os CSVs de análise após execução completa
- [ ] `python main.py` executa sem erros e o tempo total não aumenta mais que 5%
- [ ] `pytest tests/ -v --cov=src` mostra cobertura > 80% geral
