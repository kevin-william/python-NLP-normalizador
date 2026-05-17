# Plano de Implementação — Exportação de DataFrames pandas

## Visão Geral

Adicionar uma API pública que permite ao usuário obter os dados processados diretamente como `pandas.DataFrame` durante ou após a execução do pipeline. Isso permite integração programática com outros projetos Python sem precisar ler arquivos do disco.

---

## Funcionalidades a Implementar

1. **`Pipeline.to_dataframe(flow_name: str) -> pd.DataFrame`** — retorna DataFrame com tokens de um fluxo específico.
2. **`Pipeline.to_dataframe_all() -> Dict[str, pd.DataFrame]`** — retorna dicionário com DataFrames de todos os fluxos.
3. **`Pipeline.to_comparison_dataframe() -> pd.DataFrame`** — retorna DataFrame de comparação entre fluxos (similar ao `flow_comparison.csv`).
4. **`Pipeline.get_vocabulary_summary() -> pd.DataFrame`** — retorna DataFrame de resumo de vocabulário.
5. **`Pipeline.get_profiling_summary() -> pd.DataFrame`** — retorna DataFrame de métricas de performance.

---

## Estrutura de Diretórios (após implementação)

```
python-NLP-normalizador/
├── main.py                     # [REFATORADO] expõe DataFrames via API
├── src/
│   ├── pipeline.py             # [REFATORADO] métodos to_dataframe()
│   └── dataframe_exporter.py    # [NOVO] classe de exportação DataFrame
├── tests/
│   └── test_dataframe_exporter.py  # [NOVO]
└── README.md                   # [ATUALIZADO] nova seção de API
```

---

## Passo a Passo de Implementação

---

### Passo 1 — Criar `src/dataframe_exporter.py`

Criar uma classe utility que centraliza a lógica de exportação de DataFrames.

```python
# src/dataframe_exporter.py
"""
Exportação de dados processados como pandas DataFrame.

Fornece API para acesso programático aos dados do pipeline
sem necessidade de ler arquivos do disco.
"""

import logging
from typing import Dict, List, Optional

import pandas as pd

from src.parser import Article

logger = logging.getLogger(__name__)


class DataFrameExporter:
    """
    Converte dados processados do pipeline em DataFrames pandas.

    Uso típico:
        exporter = DataFrameExporter(articles, processed_tokens_by_flow)
        df_baseline = exporter.to_dataframe("baseline")
        df_all = exporter.to_dataframe_all()
    """

    def __init__(
        self,
        articles: List[Article],
        flow_outputs: Dict[str, List[List[str]]],
    ) -> None:
        """
        Args:
            articles:       Lista de Article do parser.
            flow_outputs:    Dicionário {nome_fluxo: tokens_por_artigo}.
        """
        self._articles = articles
        self._flow_outputs = flow_outputs

    def to_dataframe(self, flow_name: str) -> pd.DataFrame:
        """
        Retorna DataFrame com tokens de um fluxo específico.

        Args:
            flow_name: Nome do fluxo (ex: "baseline", "stemming").

        Returns:
            DataFrame com colunas: article_id, title, url, tokens

        Raises:
            KeyError: Se flow_name não existe.
        """
        if flow_name not in self._flow_outputs:
            raise KeyError(f"Fluxo '{flow_name}' não encontrado. Fluxos disponíveis: {list(self._flow_outputs.keys())}")

        tokens_list = self._flow_outputs[flow_name]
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
        """
        Retorna dicionário com DataFrames de todos os fluxos.

        Returns:
            Dict[str, pd.DataFrame] — {flow_name: DataFrame}
        """
        return {
            flow_name: self.to_dataframe(flow_name)
            for flow_name in self._flow_outputs.keys()
        }

    def to_comparison_dataframe(self) -> pd.DataFrame:
        """
        Retorna DataFrame de comparação entre fluxos (token a token).

        Returns:
            DataFrame com colunas: article_id, original_position,
                                   baseline, stemming, lemmatization, lemma_stem
        """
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

    def get_vocabulary_summary(self) -> pd.DataFrame:
        """
        Retorna DataFrame com resumo de vocabulário por fluxo.

        Returns:
            DataFrame com colunas: flow_name, total_tokens, unique_tokens,
                                   type_token_ratio, compression_ratio
        """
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

            compression = round(1 - unique / baseline_unique, 4) if baseline_unique else 0.0

            rows.append({
                "flow_name": flow_name,
                "total_tokens": total,
                "unique_tokens": unique,
                "type_token_ratio": round(unique / total, 4) if total else 0.0,
                "compression_ratio": compression,
            })

        return pd.DataFrame(rows)

    def get_profiling_summary(self) -> pd.DataFrame:
        """
        Retorna DataFrame vazio (placeholder para métricas de profiling).

        O profiling real é feito internamente pelo Pipeline e exportado
        para CSV. Este método existe para manter API consistente.
        """
        return pd.DataFrame(columns=[
            "phase", "total_ms", "mean_ms", "median_ms",
            "std_ms", "min_ms", "max_ms", "total_tokens", "num_articles"
        ])
```

---

### Passo 2 — Refatorar `src/pipeline.py`

Adicionar métodos públicos para expor os DataFrames.

```python
# src/pipeline.py — adicionar métodos na classe Pipeline

def get_exporter(self) -> DataFrameExporter:
    """
    Retorna DataFrameExporter com os dados processados.

    Útil para acesso programático aos DataFrames após execução.
    """
    return DataFrameExporter(self._articles, self._flow_outputs)

def to_dataframe(self, flow_name: str) -> pd.DataFrame:
    """Proxy para DataFrameExporter.to_dataframe()."""
    return self.get_exporter().to_dataframe(flow_name)

def to_dataframe_all(self) -> Dict[str, pd.DataFrame]:
    """Proxy para DataFrameExporter.to_dataframe_all()."""
    return self.get_exporter().to_dataframe_all()

def to_comparison_dataframe(self) -> pd.DataFrame:
    """Proxy para DataFrameExporter.to_comparison_dataframe()."""
    return self.get_exporter().to_comparison_dataframe()

def get_vocabulary_summary(self) -> pd.DataFrame:
    """Proxy para DataFrameExporter.get_vocabulary_summary()."""
    return self.get_exporter().get_vocabulary_summary()
```

Adicionar `_articles` e `_flow_outputs` como atributos da classe Pipeline (armazenar durante `run()`).

---

### Passo 3 — Refatorar `main.py`

Adicionar exemplo de uso da API de DataFrames ao final da execução.

```python
# main.py — ao final da função main()

# Exemplo de uso da API de DataFrames
try:
    df_baseline = pipeline.to_dataframe("baseline")
    print(f"\nDataFrame baseline: {len(df_baseline)} artigos")
    print(df_baseline.head())

    df_summary = pipeline.get_vocabulary_summary()
    print(f"\nResumo de vocabulário:\n{df_summary}")
except Exception as e:
    logger.warning("Falha ao gerar DataFrames de exemplo: %s", e)
```

---

### Passo 4 — Criar `tests/test_dataframe_exporter.py`

| # | Teste | Regra de negócio validada |
|---|-------|--------------------------|
| 1 | `test_to_dataframe_creates_dataframe` | `to_dataframe()` retorna DataFrame não vazio |
| 2 | `test_to_dataframe_correct_columns` | Colunas: `article_id`, `title`, `url`, `tokens`, `token_count` |
| 3 | `test_to_dataframe_row_count` | 1 linha por artigo |
| 4 | `test_to_dataframe_tokens_correct` | Tokens na coluna `tokens` correspondem ao fluxo |
| 5 | `test_to_dataframe_token_count` | `token_count` é igual a `len(tokens)` |
| 6 | `test_to_dataframe_unknown_flow_raises` | Fluxo inexistente lança `KeyError` |
| 7 | `test_to_dataframe_all_returns_dict` | Retorna dict com 1 DataFrame por fluxo |
| 8 | `test_to_dataframe_all_keys_are_flow_names` | Keys do dict são nomes dos fluxos |
| 9 | `test_to_comparison_dataframe_has_all_flow_columns` | Colunas incluem baseline e todos os outros fluxos |
| 10 | `test_to_comparison_dataframe_row_count` | Linhas = soma de tokens do primeiro artigo |
| 11 | `test_to_comparison_dataframe_baseline_required` | Sem baseline lança RuntimeError |
| 12 | `test_get_vocabulary_summary_columns` | Colunas: flow_name, total_tokens, unique_tokens, type_token_ratio, compression_ratio |
| 13 | `test_get_vocabulary_summary_compression_ratio` | Compression ratio = 1 - (unique / baseline_unique) |
| 14 | `test_get_vocabulary_summary_type_token_ratio` | Type-token ratio = unique / total |
| 15 | `test_empty_articles_creates_empty_dataframes` | Artigos vazios → DataFrames com 0 linhas |

**Fixtures necessárias:**

```python
@pytest.fixture
def sample_articles():
    return [
        Article(title="Artigo 1", url="https://ex.com/1", content="..."),
        Article(title="Artigo 2", url="https://ex.com/2", content="..."),
    ]

@pytest.fixture
def sample_flow_outputs():
    return {
        "baseline": [["token1", "token2"], ["token3"]],
        "stemming": [["tok1", "tok2"], ["tok3"]],
    }

@pytest.fixture
def exporter(sample_articles, sample_flow_outputs):
    return DataFrameExporter(sample_articles, sample_flow_outputs)
```

---

### Passo 5 — Atualizar `README.md`

Adicionar nova seção "API de DataFrames" após a seção "Análise de Dados com Pandas".

```markdown
## API de DataFrames

O pipeline expõe uma API para acesso programático aos dados processados como objetos `pandas.DataFrame`.

### Uso Básico

```python
from src.parser import ArticleParser
from src.normalizer import Normalizer
from src.pipeline import Pipeline
from src.flows.flow_baseline import BaselineFlow
from src.flows.flow_stemming import StemmingFlow
from src.flows.flow_lemmatization import LemmatizationFlow
from src.flows.flow_lemma_stem import LemmaStemFlow

# Configuração do pipeline
parser = ArticleParser("artigos_wikipedia.txt")
articles = parser.parse()
normalizer = Normalizer()
flows = [BaselineFlow(), StemmingFlow(), LemmatizationFlow(), LemmaStemFlow()]

# Execução
pipeline = Pipeline(flows)
pipeline.run(articles, normalizer)

# Acesso aos DataFrames
df_baseline = pipeline.to_dataframe("baseline")
df_stemming = pipeline.to_dataframe("stemming")
print(df_baseline.head())

# Todos os fluxos de uma vez
all_dfs = pipeline.to_dataframe_all()
print(f"Fluxos disponíveis: {list(all_dfs.keys())}")

# Comparação entre fluxos
df_comparison = pipeline.to_comparison_dataframe()

# Resumo de vocabulário
df_vocab = pipeline.get_vocabulary_summary()
print(df_vocab)
```

### Métodos Disponíveis

| Método | Retorno | Descrição |
|--------|---------|-----------|
| `pipeline.to_dataframe(flow_name)` | `pd.DataFrame` | DataFrame de um fluxo específico |
| `pipeline.to_dataframe_all()` | `Dict[str, pd.DataFrame]` | DataFrames de todos os fluxos |
| `pipeline.to_comparison_dataframe()` | `pd.DataFrame` | Comparação token a token entre fluxos |
| `pipeline.get_vocabulary_summary()` | `pd.DataFrame` | Resumo de vocabulário por fluxo |
| `pipeline.get_exporter()` | `DataFrameExporter` | Objeto exporter para acesso avançado |

### Estrutura dos DataFrames

**DataFrame de fluxo** (`to_dataframe`):

| Coluna | Tipo | Descrição |
|--------|------|-----------|
| `article_id` | int | ID do artigo (1-based) |
| `title` | str | Título do artigo |
| `url` | str | URL original |
| `tokens` | list[str] | Lista de tokens processados |
| `token_count` | int | Número de tokens |

**DataFrame de comparação** (`to_comparison_dataframe`):

| Coluna | Tipo | Descrição |
|--------|------|-----------|
| `article_id` | int | ID do artigo |
| `original_position` | int | Posição do token no artigo original |
| `baseline` | str | Token após baseline |
| `stemming` | str | Token após stemming |
| `lemmatization` | str | Token após lemmatization |
| `lemma_stem` | str | Token após lemma+stem |

**DataFrame de vocabulário** (`get_vocabulary_summary`):

| Coluna | Tipo | Descrição |
|--------|------|-----------|
| `flow_name` | str | Nome do fluxo |
| `total_tokens` | int | Total de tokens |
| `unique_tokens` | int | Tokens únicos (vocabulário) |
| `type_token_ratio` | float | unique / total |
| `compression_ratio` | float | 1 - (unique / baseline_unique) |
```

---

## Ordem de Implementação Sugerida

```
1. src/dataframe_exporter.py      # implementação da classe
2. tests/test_dataframe_exporter.py  # 15 testes
3. src/pipeline.py                # adicionar métodos públicos + atributos
4. main.py                        # adicionar exemplo de uso
5. README.md                      # nova seção API de DataFrames
6. pytest tests/ -v               # validar todos os testes
7. python main.py                # validar integração completa
```

---

## Critérios de Aceitação (Checklist)

- [ ] `DataFrameExporter.to_dataframe(flow_name)` retorna DataFrame com colunas corretas
- [ ] `DataFrameExporter.to_dataframe_all()` retorna dict com todos os fluxos
- [ ] `DataFrameExporter.to_comparison_dataframe()` alinha tokens por posição
- [ ] `DataFrameExporter.get_vocabulary_summary()` calcula type-token ratio e compression ratio corretamente
- [ ] `Pipeline.to_dataframe()` é um proxy para o exporter
- [ ] Todos os 15 testes passam
- [ ] `python main.py` executa sem erros e mostra exemplo de DataFrame
- [ ] Nova seção do README está clara e contém exemplos reproduzíveis