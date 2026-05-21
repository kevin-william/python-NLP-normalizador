# NLP Normalizador — Artigos Wikipedia

Pipeline de normalização de texto em português do Brasil para PLN, aplicando múltiplos fluxos de processamento sobre artigos da Wikipedia, com análise estatística e saída estruturada via **pandas**.

---

## Requisitos

- Python >= 3.10
- Dependências listadas em `requirements.txt`

---

## Instalação

```bash
# 1. Clone e entre no diretório
git clone <url-do-repositório>
cd python-NLP-normalizador

# 2. Crie e ative um virtualenv
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate   # Linux/macOS

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Baixe os recursos NLTK
python -m nltk.downloader stopwords rslp

# 5. Baixe o modelo spaCy para português
python -m spacy download pt_core_news_sm
```

---

## Como Executar

```bash
python main.py
```

O script lê `artigos_wikipedia.txt` na raiz do projeto, normaliza todos os artigos, executa os 4 fluxos de processamento e gera análises estatísticas automaticamente.

---

## Fluxos de Processamento

| # | Nome | Técnica | Saída (.txt) | Saída (.parquet) |
|---|------|---------|-------------|-----------------|
| 1 | `baseline` | Case folding + remoção de stopwords | `output/flow_baseline.txt` | `output/flow_baseline.parquet` |
| 2 | `stemming` | Baseline + Stemming NLTK (RSLP) | `output/flow_stemming.txt` | `output/flow_stemming.parquet` |
| 3 | `lemmatization` | Baseline + Lemmatização spaCy | `output/flow_lemmatization.txt` | `output/flow_lemmatization.parquet` |
| 4 | `lemma_stem` | Baseline + Lemmatização + Stemming | `output/flow_lemma_stem.txt` | `output/flow_lemma_stem.parquet` |

### Formato de saída (.txt — legado)

Cada arquivo possui **uma linha por artigo**:

```
Título do Artigo | token1 token2 token3 ...
```

### Formato de saída (.parquet — estruturado)

Cada arquivo Parquet preserva metadados completos:

| Coluna | Tipo | Descrição |
|--------|------|-----------|
| `title` | `str` | Título do artigo |
| `url` | `str` | URL original do artigo na Wikipedia |
| `tokens` | `list[str]` | Lista de tokens processados pelo fluxo |

Para carregar:

```python
import pandas as pd

df = pd.read_parquet("output/flow_baseline.parquet")
print(df.head())
```

---

## Análise de Dados com Pandas

A cada execução, o pipeline gera automaticamente análises estatísticas em `output/analysis/`:

### Arquivos gerados

| Arquivo | Conteúdo |
|---------|---------|
| `token_frequency_baseline.csv` | Frequência de tokens — baseline |
| `token_frequency_stemming.csv` | Frequência de tokens — stemming |
| `token_frequency_lemmatization.csv` | Frequência de tokens — lemmatization |
| `token_frequency_lemma_stem.csv` | Frequência de tokens — lemma+stem |
| `vocabulary_summary.csv` | Resumo comparativo de vocabulário entre fluxos |
| `flow_comparison.csv` | Tabela lado a lado: como cada fluxo transforma cada token |
| `profiling_data.csv` | Métricas de performance por artigo/fase |
| `profiling_summary.csv` | Resumo agregado de performance por fase |

### Como carregar

```python
import pandas as pd

# Resumo de vocabulário (type-token ratio, compressão por fluxo)
freq = pd.read_csv("output/analysis/vocabulary_summary.csv")
print(freq)

# Comparação token a token entre fluxos
cmp = pd.read_csv("output/analysis/flow_comparison.csv")
print(cmp.head())

# Métricas de performance
perf = pd.read_csv("output/analysis/profiling_summary.csv")
print(perf)
```

### Métricas incluídas

| Métrica | Descrição |
|---------|-----------|
| **Type-token ratio** | Razão tokens únicos / total (diversidade lexical) |
| **Compression ratio** | Redução de vocabulário em relação ao baseline |
| **Agreement rate** | % de tokens onde dois fluxos produziram resultado idêntico |
| **Token change counts** | Tokens alterados vs. preservados por fluxo |
| **Tokens/segundo** | Throughput por fase do pipeline |
| **Artigos mais lentos** | Top-N artigos com maior tempo de processamento |

---

## API de DataFrames

O pipeline expõe uma API para acesso programático aos dados processados como objetos `pandas.DataFrame`, sem precisar ler arquivos do disco.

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

# Acesso aos DataFrames pós-execução
df_baseline = pipeline.to_dataframe("baseline")
df_stemming = pipeline.to_dataframe("stemming")
print(df_baseline.head())

# Todos os fluxos de uma vez
all_dfs = pipeline.to_dataframe_all()
print(f"Fluxos disponíveis: {list(all_dfs.keys())}")

# Comparação token a token entre fluxos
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

---

## Estrutura de Diretórios

```
python-NLP-normalizador/
├── artigos_wikipedia.txt
├── main.py
├── plan.md
├── plano-refactor-com-pandas.md   # plano de integração com pandas
├── plano-dataframe-export.md      # plano de exportação de DataFrames
├── requirements.txt
├── README.md
├── exemplo_integracao.py          # exemplo de integração com outra app Python
├── src/
│   ├── __init__.py
│   ├── parser.py               # leitura e parsing do arquivo fonte
│   ├── normalizer.py           # case folding + remoção de stopwords (+ normalize_batch)
│   ├── pipeline.py             # orquestrador de fluxos + integração pandas
│   ├── analyzer.py             # análise estatística de tokens (pandas)
│   ├── comparator.py           # comparação lado a lado entre fluxos (pandas)
│   ├── dataframe_exporter.py   # exportação programática de DataFrames
│   ├── profiler.py             # profiling de performance (pandas)
│   ├── writer.py               # escrita estruturada Parquet/CSV
│   └── flows/
│       ├── __init__.py
│       ├── base_flow.py        # classe base abstrata
│       ├── flow_baseline.py    # Fluxo 1
│       ├── flow_stemming.py    # Fluxo 2
│       ├── flow_lemmatization.py  # Fluxo 3
│       └── flow_lemma_stem.py  # Fluxo 4
├── output/
│   ├── flow_baseline.txt       # saída legada (compatibilidade)
│   ├── flow_baseline.parquet   # saída estruturada
│   ├── flow_stemming.txt
│   ├── flow_stemming.parquet
│   ├── flow_lemmatization.txt
│   ├── flow_lemmatization.parquet
│   ├── flow_lemma_stem.txt
│   ├── flow_lemma_stem.parquet
│   └── analysis/               # CSVs de análise gerados automaticamente
│       ├── token_frequency_*.csv
│       ├── vocabulary_summary.csv
│       ├── flow_comparison.csv
│       ├── profiling_data.csv
│       └── profiling_summary.csv
├── logs/
│   └── nlp_pipeline.log
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_parser.py
    ├── test_normalizer.py
    ├── test_flows.py
    ├── test_writer.py
    ├── test_analyzer.py
    ├── test_comparator.py
    └── test_profiler.py
```

---

## Logging

Os logs são gravados em dois destinos simultaneamente:

| Destino | Nível | Conteúdo |
|---------|-------|---------|
| `logs/nlp_pipeline.log` | DEBUG | Todos os eventos, incluindo contagem de tokens por artigo e exemplos de transformações |
| Console (stdout) | INFO | Progresso geral, início/fim de cada etapa, taxas de concordância entre fluxos |

**Formato:** `TIMESTAMP | LEVEL | MÓDULO | Mensagem`

Informações registradas por etapa:

- **Parser:** encoding detectado, nº de artigos, títulos do primeiro e último artigo.
- **Normalizer:** tokens antes e depois da remoção de stopwords (por artigo, nível DEBUG).
- **Pipeline:** normalização em progresso, fluxos executados, tempo total.
- **Cada fluxo:** início, progresso a cada 100 artigos, arquivos de saída gerados (.txt + .parquet), total de tokens, tempo decorrido.
- **Análises:** taxas de concordância baseline vs cada fluxo (nível INFO).

---

## Como Adicionar um Novo Fluxo

1. Crie um arquivo em `src/flows/`, por exemplo `flow_meu_fluxo.py`:

```python
from typing import List
from src.flows.base_flow import AbstractFlow

class MeuFluxo(AbstractFlow):
    name = "meu_fluxo"
    output_file = "output/flow_meu_fluxo.txt"

    def process(self, tokens: List[str]) -> List[str]:
        # Sua transformação aqui
        return [t + "_transformado" for t in tokens]
```

2. Registre a instância em `main.py`:

```python
from src.flows.flow_meu_fluxo import MeuFluxo

flows = [
    BaselineFlow(),
    StemmingFlow(),
    LemmatizationFlow(),
    LemmaStemFlow(),
    MeuFluxo(),   # ← adicione aqui
]
```

Nenhuma outra alteração é necessária. O novo fluxo terá automaticamente:
- Arquivo `.txt` e `.parquet` gerados em `output/`
- Tokens incluídos nas análises de `output/analysis/`
- Participação nas comparações de concordância entre fluxos

---

## Testes

```bash
pytest tests/ -v
```

Os testes são unitários (128 testes) e não dependem do arquivo `artigos_wikipedia.txt` nem do modelo spaCy (spaCy é mockado). Os recursos NLTK são baixados automaticamente pelo `conftest.py` na primeira execução.

| Módulo de teste | Testes | Cobertura |
|----------------|--------|-----------|
| `test_parser.py` | 8 | Parsing de artigos |
| `test_normalizer.py` | 18 | Normalização individual + `normalize_batch()` |
| `test_flows.py` | 22 | Fluxos NLP + saída estruturada |
| `test_writer.py` | 12 | Escrita Parquet/CSV/TXT |
| `test_analyzer.py` | 14 | Métricas de vocabulário e frequência |
| `test_comparator.py` | 13 | Comparação entre fluxos |
| `test_dataframe_exporter.py` | 21 | Exportação programática de DataFrames |
| `test_profiler.py` | 12 | Métricas de performance |
| **Total** | **128** | — |

---

## Notas sobre Encoding

O arquivo `artigos_wikipedia.txt` pode apresentar caracteres mal codificados dependendo do ambiente. O parser usa `chardet` para detectar o encoding automaticamente e abre o arquivo com `errors="replace"` como fallback, garantindo que a leitura nunca falhe por problemas de codificação.

---

## Normalização Vetorizada

O `Normalizer` oferece dois modos de operação:

- **`normalize(text)`** — processa um texto individual (compatível com a API original).
- **`normalize_batch(texts)`** — processa múltiplos textos via `pandas.Series.str`, produzindo resultados idênticos ao modo individual com melhor desempenho para grandes volumes.

Para usar o modo batch no pipeline, instancie com `Pipeline(flows, use_batch_normalization=True)`.
