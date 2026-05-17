# Plano de Implementação — NLP Normalizador de Artigos Wikipedia

## Visão Geral

Script Python para leitura, parsing e normalização de artigos da Wikipedia em português do Brasil, com múltiplos fluxos de processamento NLP, logging estruturado e saída por arquivo.

---

## Estrutura de Diretórios Esperada

```
python-NLP-normalizador/
├── artigos_wikipedia.txt       # arquivo fonte (já existe)
├── plan.md                     # este arquivo
├── README.md                   # documentação do projeto
├── main.py                     # ponto de entrada
├── src/
│   ├── __init__.py
│   ├── parser.py               # leitura e parsing do arquivo fonte
│   ├── normalizer.py           # case folding + remoção de stopwords
│   ├── pipeline.py             # orquestrador de fluxos (extensível)
│   └── flows/
│       ├── __init__.py
│       ├── base_flow.py        # classe base abstrata para fluxos
│       ├── flow_baseline.py    # Fluxo 1: case folding + stopwords
│       ├── flow_stemming.py    # Fluxo 2: stemming (NLTK)
│       ├── flow_lemmatization.py  # Fluxo 3: lemmatização (spaCy)
│       └── flow_lemma_stem.py  # Fluxo 4: lemmatização + stemming
├── output/
│   ├── flow_baseline.txt
│   ├── flow_stemming.txt
│   ├── flow_lemmatization.txt
│   └── flow_lemma_stem.txt
├── logs/
│   └── nlp_pipeline.log        # log gerado em runtime
├── tests/
│   ├── __init__.py
│   ├── test_parser.py
│   ├── test_normalizer.py
│   └── test_flows.py
└── requirements.txt
```

---

## Passo a Passo de Implementação

### Passo 1 — Parser (`src/parser.py`)

**Objetivo:** ler `artigos_wikipedia.txt` e retornar uma lista de objetos `Article`.

- Detectar a codificação do arquivo (o arquivo apresenta caracteres mal interpretados, verificar se é UTF-8 ou Latin-1/ISO-8859-1 e tratar com `chardet` ou tentativa sequencial).
- Percorrer o arquivo linha a linha acumulando conteúdo entre os delimitadores:
  - Início de artigo: linha que contém `===== ARTICLE START =====`
  - Linha de título: linha que começa com `Title:`
  - Linha de URL: linha que começa com `URL:`
  - Segunda linha separadora: `=========================` (indica fim do cabeçalho, início do corpo)
  - Fim de artigo: linha que contém `===== ARTICLE END =====`
- Criar um dataclass/namedtuple `Article` com campos: `title`, `url`, `content` (string bruta do corpo).
- Retornar `List[Article]`.
- Logar: quantidade de artigos carregados, título do primeiro e do último artigo.

---

### Passo 2 — Normalização Base (`src/normalizer.py`)

**Objetivo:** transformar o texto bruto em texto normalizado.

- **Case folding:** converter todo o texto para minúsculas com `str.lower()`.
- **Remoção de pontuação e caracteres especiais:** usar `re` para remover tudo que não seja letra, número ou espaço.
- **Tokenização simples:** `str.split()` para obter lista de tokens.
- **Remoção de stopwords:** usar `nltk.corpus.stopwords.words('portuguese')` e filtrar os tokens.
- Retornar a lista de tokens normalizados.
- Logar: total de tokens antes e depois da remoção de stopwords por artigo.

---

### Passo 3 — Classe Base de Fluxo (`src/flows/base_flow.py`)

**Objetivo:** definir contrato que todos os fluxos devem respeitar.

```
AbstractFlow
├── name: str          (identificador do fluxo)
├── output_file: str   (caminho do arquivo de saída)
├── process(tokens: List[str]) -> List[str]   (método abstrato)
└── run(articles: List[Article]) -> None      (orquestra process + escrita + log)
```

- O método `run` deve:
  1. Para cada artigo: chamar `process(tokens)` com os tokens normalizados.
  2. Acumular resultados.
  3. Gravar o arquivo de saída.
  4. Registrar logs.

---

### Passo 4 — Implementação dos Fluxos

#### Fluxo 1 — Baseline (`src/flows/flow_baseline.py`)
- `process`: retorna os tokens já normalizados sem transformação adicional.
- Saída: `output/flow_baseline.txt`
- Formato de saída: uma linha por artigo com `title | tokens separados por espaço`.

#### Fluxo 2 — Stemming (`src/flows/flow_stemming.py`)
- Dependência: `nltk` + `nltk.stem.RSLPStemmer` (stemmer para português).
- `process`: aplica stemming em cada token normalizado.
- Saída: `output/flow_stemming.txt`
- Logar: exemplos de tokens → stems (primeiros 10 do primeiro artigo).

#### Fluxo 3 — Lemmatização (`src/flows/flow_lemmatization.py`)
- Dependência: `spacy` + modelo `pt_core_news_sm` (ou `pt_core_news_lg`).
- `process`: reconstruir texto a partir dos tokens, passar pelo pipeline spaCy e extrair `token.lemma_`.
- Saída: `output/flow_lemmatization.txt`
- Logar: exemplos de tokens → lemas (primeiros 10 do primeiro artigo).

#### Fluxo 4 — Lemmatização + Stemming (`src/flows/flow_lemma_stem.py`)
- `process`: aplica lemmatização (spaCy) e em seguida stemming (RSLP) em cada token.
- Saída: `output/flow_lemma_stem.txt`
- Logar: exemplos de tokens → lemas → stems (primeiros 10 do primeiro artigo).

---

### Passo 5 — Pipeline (`src/pipeline.py`)

**Objetivo:** orquestrar todos os fluxos de forma extensível.

- Receber uma lista de instâncias de `AbstractFlow`.
- Para cada fluxo: chamar `flow.run(articles)`.
- Registrar início e fim de cada fluxo com timestamp no log.
- Para adicionar um novo fluxo no futuro: criar a classe em `src/flows/` e registrá-la na lista em `main.py`. Nenhuma outra alteração é necessária.

---

### Passo 6 — Ponto de Entrada (`main.py`)

- Configurar logging global (arquivo `logs/nlp_pipeline.log` + console).
- Instanciar parser e carregar artigos.
- Instanciar normalizer.
- Registrar fluxos na lista do pipeline.
- Executar pipeline.
- Logar sumário final: tempo total de execução, fluxos executados, arquivos gerados.

---

### Passo 7 — Logging

- Usar o módulo `logging` da stdlib Python.
- Configuração:
  - Handler de arquivo: `logs/nlp_pipeline.log` (modo append), nível `DEBUG`.
  - Handler de console: nível `INFO`.
  - Formato: `%(asctime)s | %(levelname)s | %(name)s | %(message)s`
- Cada módulo cria seu próprio logger com `logging.getLogger(__name__)`.
- Informações a logar por etapa:
  - **Parser:** arquivo aberto, encoding detectado, nº de artigos, títulos do primeiro/último artigo.
  - **Normalizer:** artigo processado, nº tokens pré/pós stopwords.
  - **Cada fluxo (início):** nome do fluxo, nº de artigos a processar, timestamp de início.
  - **Cada fluxo (progresso):** a cada N artigos (ex: 100), logar progresso percentual.
  - **Cada fluxo (fim):** arquivo de saída gerado, nº total de tokens processados, tempo decorrido.
  - **Pipeline:** ordem dos fluxos, tempo total.

---

### Passo 8 — Dependências (`requirements.txt`)

```
nltk>=3.8
spacy>=3.7
chardet>=5.0
```

Após instalação, baixar recursos:
```bash
python -m nltk.downloader stopwords rslp
python -m spacy download pt_core_news_sm
```

---

## Passo a Passo de Testes

### Estrutura dos Testes

Usar `pytest`. Os testes devem validar regras de negócio sem depender do arquivo real — usar dados sintéticos (fixtures).

---

### `tests/test_parser.py`

| Teste | Regra de negócio validada |
|---|---|
| `test_parse_single_article` | Um bloco com START/END retorna exatamente 1 artigo |
| `test_parse_multiple_articles` | N blocos retornam N artigos |
| `test_article_fields` | `title`, `url` e `content` são extraídos corretamente |
| `test_empty_content_article` | Artigo sem corpo retorna `content` vazio (não erro) |
| `test_no_articles` | Arquivo sem nenhum bloco retorna lista vazia |
| `test_article_without_end_delimiter` | Artigo sem ARTICLE END é descartado ou tratado com segurança |
| `test_encoding_handling` | Texto com caracteres acentuados é lido sem erro |

---

### `tests/test_normalizer.py`

| Teste | Regra de negócio validada |
|---|---|
| `test_case_folding` | Todo texto é convertido para minúsculas |
| `test_punctuation_removal` | Pontuação é removida dos tokens |
| `test_stopwords_removed` | Tokens que são stopwords do PT-BR são removidos |
| `test_non_stopwords_kept` | Tokens relevantes não são removidos |
| `test_empty_input` | Texto vazio retorna lista vazia sem erro |
| `test_only_stopwords` | Texto composto apenas de stopwords retorna lista vazia |
| `test_numbers_handling` | Definir e validar comportamento esperado para tokens numéricos |

---

### `tests/test_flows.py`

| Teste | Regra de negócio validada |
|---|---|
| `test_baseline_passthrough` | Fluxo 1 não altera tokens normalizados |
| `test_stemming_reduces_tokens` | Stemming reduz ou iguala o comprimento dos tokens |
| `test_stemming_deterministic` | Mesmo input → mesmo output |
| `test_lemmatization_returns_base_form` | Lemas são formas canônicas válidas |
| `test_lemma_stem_applies_both` | Fluxo 4 aplica primeiro lema depois stem |
| `test_output_file_created` | Após `run()`, o arquivo de saída é criado em `output/` |
| `test_output_file_has_correct_lines` | Arquivo de saída tem uma linha por artigo |
| `test_new_flow_can_be_registered` | Registrar uma nova subclasse de `AbstractFlow` no pipeline funciona sem alterar código existente |

---

## Passo a Passo do `README.md`

O arquivo `README.md` deverá conter:

1. **Título e descrição** do projeto
2. **Requisitos** (Python >=3.10, dependências)
3. **Instalação** (clone, criação de virtualenv, `pip install -r requirements.txt`, download de recursos NLTK/spaCy)
4. **Como executar** (`python main.py`)
5. **Descrição dos fluxos** (tabela com nome, técnica, arquivo de saída)
6. **Estrutura de diretórios** (árvore)
7. **Logging** (onde encontrar os logs, o que está registrado)
8. **Como adicionar um novo fluxo** (passo a passo: criar classe, herdar `AbstractFlow`, registrar em `main.py`)
9. **Testes** (`pytest tests/`)
10. **Notas sobre encoding** (o arquivo fonte pode estar em Latin-1; o parser trata automaticamente)

---

## Ordem de Implementação Sugerida

```
1. requirements.txt
2. src/parser.py          + tests/test_parser.py
3. src/normalizer.py      + tests/test_normalizer.py
4. src/flows/base_flow.py
5. src/flows/flow_baseline.py    + teste correspondente
6. src/flows/flow_stemming.py    + teste correspondente
7. src/flows/flow_lemmatization.py + teste correspondente
8. src/flows/flow_lemma_stem.py  + teste correspondente
9. src/pipeline.py
10. main.py
11. README.md
```
