"""Interface abstrata VectorStore e implementações ChromaDB (local) e Supabase (pgvector)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from supabase import Client, create_client

from config import settings
from ingestion import DocumentChunk


@dataclass(frozen=True)
class SearchResult:
    """Resultado de busca semântica retornado pelo banco vetorial."""

    text: str
    document: str
    page: int
    chunk_index: int
    score: float


class VectorStore(ABC):
    """Contrato abstrato para bancos vetoriais (permite trocar Chroma por Supabase)."""

    @abstractmethod
    def adicionar(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        """Armazena chunks e seus embeddings e retorna a quantidade indexada."""

    @abstractmethod
    def buscar(
        self,
        embedding_consulta: list[float],
        top_k: int = settings.top_k,
    ) -> list[SearchResult]:
        """Retorna os top-k trechos mais similares ao embedding da consulta."""

    @abstractmethod
    def limpar(self) -> None:
        """Remove todos os registros armazenados na coleção/tabela."""

    @abstractmethod
    def contar(self) -> int:
        """Retorna a quantidade total de chunks armazenados."""

    @abstractmethod
    def listar_documentos(self) -> list[str]:
        """Retorna a lista ordenada dos nomes de documentos indexados."""

    @abstractmethod
    def remover_documento(self, nome_documento: str) -> None:
        """Remove todos os chunks pertencentes a um documento específico."""


class ChromaStore(VectorStore):
    """Implementação persistida em disco usando ChromaDB local."""

    def __init__(
        self,
        persist_dir: Path = settings.chroma_dir,
        collection_name: str = settings.chroma_collection_name,
    ) -> None:
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._obter_colecao()

    def _obter_colecao(self):
        """Obtém ou recria a coleção pelo nome, evitando referência obsoleta em cache."""
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def adicionar(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        """Insere ou atualiza chunks e embeddings no ChromaDB."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Quantidade de chunks ({len(chunks)}) difere de embeddings ({len(embeddings)})."
            )

        ids = [f"{c.document}::p{c.page}::c{c.chunk_index}" for c in chunks]
        documentos = [c.text for c in chunks]
        metadados = [
            {
                "document": c.document,
                "page": c.page,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ]

        self._obter_colecao().upsert(
            ids=ids,
            documents=documentos,
            embeddings=embeddings,
            metadatas=metadados,
        )
        return len(chunks)

    def buscar(
        self,
        embedding_consulta: list[float],
        top_k: int = settings.top_k,
    ) -> list[SearchResult]:
        """Busca os top-k trechos mais próximos por similaridade de cosseno."""
        total = self.contar()
        if total == 0:
            return []

        k_efetivo = min(max(1, top_k), total)
        bruto = self._obter_colecao().query(
            query_embeddings=[embedding_consulta],
            n_results=k_efetivo,
            include=["documents", "metadatas", "distances"],
        )

        docs = bruto.get("documents", [[]])[0]
        metas = bruto.get("metadatas", [[]])[0]
        distancias = bruto.get("distances", [[]])[0]

        resultados: list[SearchResult] = []
        for texto, meta, distancia in zip(docs, metas, distancias):
            resultados.append(
                SearchResult(
                    text=texto,
                    document=str(meta.get("document", "")),
                    page=int(meta.get("page", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=round(1.0 - float(distancia), 4),
                )
            )
        return resultados

    def limpar(self) -> None:
        """Apaga e recria a coleção para permitir reindexação limpa."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._obter_colecao()

    def contar(self) -> int:
        """Retorna o total de chunks persistidos na coleção."""
        return self._obter_colecao().count()

    def listar_documentos(self) -> list[str]:
        """Retorna os nomes distintos de documentos armazenados no ChromaDB."""
        dados = self._obter_colecao().get(include=["metadatas"])
        metas = dados.get("metadatas") or []
        return sorted({str(m.get("document", "")) for m in metas if m and m.get("document")})

    def remover_documento(self, nome_documento: str) -> None:
        """Remove todos os chunks de um documento específico no ChromaDB."""
        self._obter_colecao().delete(where={"document": nome_documento})


class SupabaseStore(VectorStore):
    """Implementação remota usando Supabase Postgres com pgvector."""

    def __init__(
        self,
        url: str = settings.supabase_url,
        service_role_key: str = settings.supabase_service_role_key,
        table_name: str = "chunks",
        rpc_name: str = "buscar_chunks",
    ) -> None:
        if not url or not service_role_key:
            settings.validar_supabase()
        self.table_name = table_name
        self.rpc_name = rpc_name
        self._client: Client = create_client(url, service_role_key)

    def adicionar(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        """Insere ou atualiza chunks no Supabase usando chunk_uid para evitar duplicatas."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Quantidade de chunks ({len(chunks)}) difere de embeddings ({len(embeddings)})."
            )

        registros = [
            {
                "chunk_uid": f"{c.document}::p{c.page}::c{c.chunk_index}",
                "documento": c.document,
                "pagina": c.page,
                "chunk_index": c.chunk_index,
                "texto": c.text,
                "embedding": emb,
            }
            for c, emb in zip(chunks, embeddings)
        ]

        tamanho_lote = 100
        for inicio in range(0, len(registros), tamanho_lote):
            lote = registros[inicio : inicio + tamanho_lote]
            self._client.table(self.table_name).upsert(
                lote,
                on_conflict="chunk_uid",
            ).execute()

        return len(chunks)

    def buscar(
        self,
        embedding_consulta: list[float],
        top_k: int = settings.top_k,
    ) -> list[SearchResult]:
        """Executa busca por similaridade de cosseno via função SQL buscar_chunks."""
        resposta = self._client.rpc(
            self.rpc_name,
            {
                "query_embedding": embedding_consulta,
                "match_count": max(1, top_k),
            },
        ).execute()

        linhas = resposta.data or []
        return [
            SearchResult(
                text=str(linha["texto"]),
                document=str(linha["documento"]),
                page=int(linha["pagina"]),
                chunk_index=int(linha["chunk_index"]),
                score=round(float(linha["similaridade"]), 4),
            )
            for linha in linhas
        ]

    def limpar(self) -> None:
        """Remove todos os chunks da tabela para permitir reindexação limpa."""
        self._client.table(self.table_name).delete().gt("id", 0).execute()

    def contar(self) -> int:
        """Retorna a quantidade total de chunks armazenados no Supabase."""
        resposta = (
            self._client.table(self.table_name)
            .select("id", count="exact", head=True)
            .execute()
        )
        return int(resposta.count or 0)

    def listar_documentos(self) -> list[str]:
        """Retorna os nomes distintos de documentos armazenados no Supabase."""
        resposta = self._client.table(self.table_name).select("documento").execute()
        linhas = resposta.data or []
        return sorted({str(linha["documento"]) for linha in linhas if linha.get("documento")})

    def remover_documento(self, nome_documento: str) -> None:
        """Remove todos os chunks de um documento específico no Supabase."""
        self._client.table(self.table_name).delete().eq("documento", nome_documento).execute()


def criar_vector_store(provedor: str | None = None) -> VectorStore:
    """Instancia o VectorStore conforme STORE_PROVIDER ('chroma' ou 'supabase')."""
    escolha = (provedor or settings.store_provider or "chroma").strip().lower()
    if escolha == "chroma":
        return ChromaStore()
    if escolha == "supabase":
        return SupabaseStore()
    raise ValueError(
        f"STORE_PROVIDER inválido: '{escolha}'. Use 'chroma' ou 'supabase'."
    )
