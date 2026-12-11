"""Geração de embeddings locais com sentence-transformers."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from config import settings


@lru_cache(maxsize=2)
def _carregar_modelo(nome_modelo: str) -> SentenceTransformer:
    """Carrega o modelo em cache; prioriza cache local para evitar chamadas de rede."""
    try:
        return SentenceTransformer(nome_modelo, local_files_only=True)
    except OSError:
        return SentenceTransformer(nome_modelo)


class EmbeddingService:
    """Serviço para converter textos e consultas em vetores numéricos."""

    def __init__(self, model_name: str = settings.embedding_model_name) -> None:
        self.model_name = model_name

    @property
    def modelo(self) -> SentenceTransformer:
        """Retorna a instância carregada do modelo SentenceTransformer."""
        return _carregar_modelo(self.model_name)

    def gerar_embeddings(self, textos: list[str]) -> list[list[float]]:
        """Gera embeddings normalizados para uma lista de trechos de texto."""
        if not textos:
            return []

        vetores = self.modelo.encode(
            textos,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vetores.tolist()

    def gerar_embedding_pergunta(self, pergunta: str) -> list[float]:
        """Gera o embedding normalizado para uma pergunta do usuário."""
        limpa = pergunta.strip()
        if not limpa:
            raise ValueError("A pergunta para gerar embedding não pode estar vazia.")

        return self.gerar_embeddings([limpa])[0]
