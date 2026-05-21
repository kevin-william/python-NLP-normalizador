"""
Exemplo de integração: NLP Normalizador → outra aplicação

Este arquivo mostra como consumir os DataFrames gerados pelo pipeline
a partir de outra aplicação Python.
"""

import pandas as pd
from src.parser import ArticleParser
from src.normalizer import Normalizer
from src.pipeline import Pipeline
from src.flows.flow_baseline import BaselineFlow
from src.flows.flow_stemming import StemmingFlow
from src.flows.flow_lemmatization import LemmatizationFlow
from src.flows.flow_lemma_stem import LemmaStemFlow


def processar_e_enviar_para_outro_app():
    """
    Executa o pipeline e passa os DataFrames para outra função.
    """
    # 1. Setup do pipeline
    parser = ArticleParser("artigos_wikipedia.txt")
    articles = parser.parse()
    normalizer = Normalizer()
    flows = [
        BaselineFlow(),
        StemmingFlow(),
        LemmatizationFlow(),
        LemmaStemFlow()
    ]
    pipeline = Pipeline(flows)

    # 2. Executa o pipeline
    pipeline.run(articles, normalizer)

    # 3. Obtém os DataFrames
    df_baseline = pipeline.to_dataframe("baseline")
    df_stemming = pipeline.to_dataframe("stemming")
    df_comparison = pipeline.to_comparison_dataframe()
    df_vocabulary = pipeline.get_vocabulary_summary()

    # 4. Envia para outra aplicação
    receber_dados_do_nlp(df_baseline, df_stemming, df_comparison, df_vocabulary)


def receber_dados_do_nlp(
    df_baseline: pd.DataFrame,
    df_stemming: pd.DataFrame,
    df_comparison: pd.DataFrame,
    df_vocabulary: pd.DataFrame
):
    """
    Exemplo de função que recebe os DataFrames do pipeline NLP.
    Esta função-simulação representa sua outra aplicação.
    """
    print("=" * 60)
    print("APLICAÇÃO RECEBE OS DATAFRAMES")
    print("=" * 60)

    print(f"\n1. DataFrame baseline: {len(df_baseline)} artigos")
    print(df_baseline[["title", "token_count"]].head())

    print(f"\n2. DataFrame stemming: {len(df_stemming)} artigos")
    print(df_stemming[["title", "token_count"]].head())

    print(f"\n3. DataFrame comparação: {len(df_comparison)} tokens")
    print(df_comparison.head())

    print(f"\n4. Resumo vocabulário:")
    print(df_vocabulary)

    print(f"\n5. Exemplo: token_count médio baseline = {df_baseline['token_count'].mean():.1f}")
    print(f"   Exemplo: total stemming = {df_stemming['token_count'].sum()} tokens")


def consumir_somente_um_fluxo():
    """
    Caso de uso: você só precisa do DataFrame de um fluxo específico.
    """
    parser = ArticleParser("artigos_wikipedia.txt")
    articles = parser.parse()
    normalizer = Normalizer()

    pipeline = Pipeline([BaselineFlow(), StemmingFlow()])
    pipeline.run(articles, normalizer)

    df_stemming = pipeline.to_dataframe("stemming")
    print(f"Tokens stemming: {df_stemming['token_count'].sum()}")
    return df_stemming


def consumir_todos_os_fluxos():
    """
    Caso de uso: iterar sobre todos os fluxos.
    """
    parser = ArticleParser("artigos_wikipedia.txt")
    articles = parser.parse()
    normalizer = Normalizer()
    flows = [
        BaselineFlow(),
        StemmingFlow(),
        LemmatizationFlow(),
        LemmaStemFlow()
    ]

    pipeline = Pipeline(flows)
    pipeline.run(articles, normalizer)

    todos_dfs = pipeline.to_dataframe_all()

    print("Todos os DataFrames disponíveis:")
    for nome, df in todos_dfs.items():
        print(f"  {nome}: {len(df)} artigos, {df['token_count'].sum()} tokens")

    return todos_dfs


if __name__ == "__main__":
    print("Exemplo 1: Processar e enviar")
    processar_e_enviar_para_outro_app()

    print("\n" + "=" * 60)
    print("Exemplo 2: Consumir apenas stemming")
    consumir_somente_um_fluxo()

    print("\n" + "=" * 60)
    print("Exemplo 3: Todos os fluxos")
    consumir_todos_os_fluxos()