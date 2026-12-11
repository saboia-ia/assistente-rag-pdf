"""Configurações centralizadas e leitura de variáveis de ambiente do projeto."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "120"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "20"))


@dataclass(frozen=True)
class Settings:
    """Parâmetros imutáveis de configuração do pipeline RAG."""

    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    pdfs_dir: Path = BASE_DIR / "data" / "pdfs"
    questions_csv_path: Path = BASE_DIR / "data" / "perguntas.csv"
    chroma_dir: Path = BASE_DIR / "chroma_db"
    evaluation_output_path: Path = BASE_DIR / "resultados_avaliacao.csv"

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    gemini_embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()

    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "gemini").strip().lower()
    store_provider: str = os.getenv("STORE_PROVIDER", "chroma").strip().lower()
    supabase_url: str = os.getenv("SUPABASE_URL", "").strip()
    supabase_service_role_key: str = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()

    embedding_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"
    chroma_collection_name: str = "rag_portfolio_docs"

    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = CHUNK_OVERLAP
    top_k: int = 4

    def validar_chave_api(self) -> None:
        """Garante que a chave do Gemini foi configurada antes de chamar o LLM."""
        if not self.gemini_api_key or self.gemini_api_key == "sua_chave_gemini_aqui":
            raise ValueError(
                "GEMINI_API_KEY não configurada. "
                "Copie .env.example para .env e informe sua chave válida."
            )

    def validar_supabase(self) -> None:
        """Garante que URL e service_role key do Supabase foram configuradas."""
        if not self.supabase_url or not self.supabase_service_role_key:
            raise ValueError(
                "SUPABASE_URL e SUPABASE_SERVICE_ROLE_KEY devem estar configuradas no .env "
                "quando STORE_PROVIDER=supabase."
            )


settings = Settings()
