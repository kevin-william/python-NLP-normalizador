# NLP Normalizador — Artigos Wikipedia

Pipeline de normalização de texto em português do Brasil para PLN, aplicando múltiplos fluxos de processamento sobre artigos da Wikipedia.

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

O script lê `artigos_wikipedia.txt` na raiz do projeto, normaliza todos os artigos e executa os 4 fluxos de processamento.

---

## Fluxos de Processamento

| # | Nome | Técnica | Arquivo de saída |
|---|------|---------|-----------------|
| 1 | `baseline` | Case folding + remoção de stopwords | `output/flow_baseline.txt` |
| 2 | `stemming` | Baseline + Stemming NLTK (RSLP) | `output/flow_stemming.txt` |
| 3 | `lemmatization` | Baseline + Lemmatização spaCy | `output/flow_lemmatization.txt` |
| 4 | `lemma_stem` | Baseline + Lemmatização + Stemming | `output/flow_lemma_stem.txt` |

### Formato de saída

Cada arquivo possui **uma linha por artigo**:

```
Título do Artigo | token1 token2 token3 ...
```

---

## Estrutura de Diretórios

```
python-NLP-normalizador/
├── artigos_wikipedia.txt       # arquivo fonte
├── main.py                     # ponto de entrada
├── plan.md                     # plano de implementação
├── requirements.txt
├── README.md
├── src/
│   ├── parser.py               # leitura e parsing do arquivo fonte
│   ├── normalizer.py           # case folding + remoção de stopwords
│   ├── pipeline.py             # orquestrador de fluxos
│   └── flows/
│       ├── base_flow.py        # classe base abstrata
│       ├── flow_baseline.py    # Fluxo 1
│       ├── flow_stemming.py    # Fluxo 2
│       ├── flow_lemmatization.py  # Fluxo 3
│       └── flow_lemma_stem.py  # Fluxo 4
├── output/                     # arquivos gerados (criado em runtime)
├── logs/                       # logs gerados (criado em runtime)
│   └── nlp_pipeline.log
└── tests/
    ├── conftest.py
    ├── test_parser.py
    ├── test_normalizer.py
    └── test_flows.py
```

---

## Logging

Os logs são gravados em dois destinos simultaneamente:

| Destino | Nível | Conteúdo |
|---------|-------|---------|
| `logs/nlp_pipeline.log` | DEBUG | Todos os eventos, incluindo contagem de tokens por artigo e exemplos de transformações |
| Console (stdout) | INFO | Progresso geral, início/fim de cada etapa |

**Formato:** `TIMESTAMP | LEVEL | MÓDULO | Mensagem`

Informações registradas por etapa:

- **Parser:** encoding detectado, nº de artigos, títulos do primeiro e último artigo.
- **Normalizer:** tokens antes e depois da remoção de stopwords (por artigo, nível DEBUG).
- **Pipeline:** normalização em progresso, fluxos executados, tempo total.
- **Cada fluxo:** início, progresso a cada 100 artigos, arquivo de saída gerado, total de tokens, tempo decorrido.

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

Nenhuma outra alteração é necessária.

---

## Testes

```bash
pytest tests/ -v
```

Os testes são unitários e não dependem do arquivo `artigos_wikipedia.txt` nem do modelo spaCy (spaCy é mockado). Os recursos NLTK são baixados automaticamente pelo `conftest.py` na primeira execução.

---

## Notas sobre Encoding

O arquivo `artigos_wikipedia.txt` pode apresentar caracteres mal codificados dependendo do ambiente. O parser usa `chardet` para detectar o encoding automaticamente e abre o arquivo com `errors="replace"` como fallback, garantindo que a leitura nunca falhe por problemas de codificação.
