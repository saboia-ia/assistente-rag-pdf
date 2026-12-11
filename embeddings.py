"""Geração de embeddings via API do Gemini (leve/Vercel) ou modelo local."""

from functools import lru_cache
import math

from google import genai
from google.genai import types

from config import settings

EMBEDDING_DIMENSIONS = 384


@lru_cache(maxsize=2)
def _carregar_modelo_local(nome_modelo: str):
    """Carrega sentence-transformers sob demanda (apenas em ambiente local)."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(nome_modelo, local_files_only=True)
    except OSError:
        return SentenceTransformer(nome_modelo)


def _normalizar_l2(vetor: list[float]) -> list[float]:
    """Normaliza um vetor pela norma L2 para consistência na distância cosseno."""
    norma = math.sqrt(sum(v * v for v in vetor))
    if norma == 0.0:
        return vetor
    return [v / norma for v in vetor]


class EmbeddingService:
    """Serviço para converter textos e consultas em vetores numéricos (384 dims)."""

    def __init__(
        self,
        model_name: str = settings.embedding_model_name,
        provider: str = settings.embedding_provider,
    ) -> None:
        self.model_name = model_name
        self.provider = (provider or "gemini").strip().lower()
        self._gemini_client: genai.Client | None = None

    def _obter_cliente_gemini(self) -> genai.Client:
        """Inicializa o cliente Gemini para embeddings após validar a chave."""
        if self._gemini_client is None:
            settings.validar_chave_api()
            self._gemini_client = genai.Client(api_key=settings.gemini_api_key)
        return self._gemini_client

    def _gerar_embeddings_gemini(self, textos: list[str]) -> list[list[float]]:
        """Gera embeddings de 384 dimensões usando a API do Gemini em lotes."""
        cliente = self._obter_cliente_gemini()
        vetores: list[list[float]] = []
        tamanho_lote = 50

        for inicio in range(0, len(textos), tamanho_lote):
            lote = textos[inicio : inicio + tamanho_lote]
            resposta = cliente.models.embed_content(
                model=settings.gemini_embedding_model,
                contents=lote,
                config=types.EmbedContentConfig(
                    output_dimensionality=EMBEDDING_DIMENSIONS
                ),
            )
            for item in resposta.embeddings or []:
                vetores.append(_normalizar_l2(list(item.values)))

        return vetores

    def gerar_embeddings(self, textos: list[str]) -> list[list[float]]:
        """Gera embeddings normalizados para uma lista de trechos de texto."""
        if not textos:
            return []

        if self.provider == "local":
            modelo = _carregar_modelo_local(self.model_name)
            vetores = modelo.encode(
                textos,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return vetores.tolist()

        if self.provider == "gemini":
            return self._gerar_embeddings_gemini(textos)

        raise ValueError(
            f"EMBEDDING_PROVIDER inválido: '{self.provider}'. Use 'gemini' ou 'local'."
        )

    def gerar_embedding_pergunta(self, pergunta: str) -> list[float]:
        """Gera o embedding normalizado para uma pergunta do usuário."""
        limpa = pergunta.strip()
        if not limpa:
            raise ValueError("A pergunta para gerar embedding não pode estar vazia.")

        return self.gerar_embeddings([limpa])[0]
