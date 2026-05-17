"""
Testes para src/parser.py.

Usa arquivos temporários (tmp_path) para não depender do arquivo real.
"""

import pytest

from src.parser import Article, ArticleParser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_file(tmp_path, content: str, encoding: str = "utf-8"):
    """Escreve um arquivo temporário e retorna o path como string."""
    p = tmp_path / "artigos.txt"
    p.write_text(content, encoding=encoding)
    return str(p)


def _single_article(title="Cor", url="https://pt.wikipedia.org/wiki/Cor", body="Corpo do artigo."):
    return (
        "===== ARTICLE START =====\n"
        f"Title: {title}\n"
        f"URL: {url}\n"
        "=========================\n"
        f"{body}\n"
        "===== ARTICLE END =====\n"
    )


# ---------------------------------------------------------------------------
# Testes
# ---------------------------------------------------------------------------

class TestParser:

    def test_parse_single_article(self, tmp_path):
        """Um bloco START/END retorna exatamente 1 artigo."""
        path = _write_file(tmp_path, _single_article())
        articles = ArticleParser(path).parse()
        assert len(articles) == 1

    def test_parse_multiple_articles(self, tmp_path):
        """N blocos retornam N artigos."""
        content = _single_article("A") + _single_article("B") + _single_article("C")
        path = _write_file(tmp_path, content)
        articles = ArticleParser(path).parse()
        assert len(articles) == 3

    def test_article_fields(self, tmp_path):
        """title, url e content são extraídos corretamente."""
        body = "Luz visível é a parte do espectro eletromagnético."
        path = _write_file(
            tmp_path,
            _single_article(title="Cor", url="https://pt.wikipedia.org/wiki/Cor", body=body),
        )
        article = ArticleParser(path).parse()[0]
        assert article.title == "Cor"
        assert article.url == "https://pt.wikipedia.org/wiki/Cor"
        assert body in article.content

    def test_empty_content_article(self, tmp_path):
        """Artigo sem corpo retorna content vazio sem lançar exceção."""
        content = (
            "===== ARTICLE START =====\n"
            "Title: Vazio\n"
            "URL: https://pt.wikipedia.org/wiki/Vazio\n"
            "=========================\n"
            "===== ARTICLE END =====\n"
        )
        path = _write_file(tmp_path, content)
        articles = ArticleParser(path).parse()
        assert len(articles) == 1
        assert articles[0].content == ""

    def test_no_articles(self, tmp_path):
        """Arquivo sem nenhum bloco retorna lista vazia."""
        path = _write_file(tmp_path, "Texto qualquer sem delimitadores.\n")
        articles = ArticleParser(path).parse()
        assert articles == []

    def test_article_without_end_delimiter(self, tmp_path):
        """Artigo sem ARTICLE END é descartado — nenhum erro é lançado."""
        content = (
            "===== ARTICLE START =====\n"
            "Title: Incompleto\n"
            "URL: https://example.com\n"
            "=========================\n"
            "Corpo sem fechamento.\n"
            # sem ARTICLE END
        )
        path = _write_file(tmp_path, content)
        articles = ArticleParser(path).parse()
        assert articles == []

    def test_encoding_handling(self, tmp_path):
        """Texto com caracteres acentuados em UTF-8 é lido sem erro."""
        body = "Física quântica: átomos, óptica, termodinâmica."
        path = _write_file(tmp_path, _single_article(body=body), encoding="utf-8")
        articles = ArticleParser(path).parse()
        assert len(articles) == 1
        assert "átomos" in articles[0].content

    def test_returns_article_dataclass(self, tmp_path):
        """O tipo retornado é Article."""
        path = _write_file(tmp_path, _single_article())
        article = ArticleParser(path).parse()[0]
        assert isinstance(article, Article)
