"""API FastAPI para deploy serverless na Vercel."""

from functools import lru_cache
from pathlib import Path
import sys
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ingestion import PDFIngestionError
from rag import LLMServiceError, RAGPipeline
from vector_store import criar_vector_store

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

app = FastAPI(title="Assistente RAG para Documentos PDF")


class PerguntaPayload(BaseModel):
    """Corpo da requisição de pergunta ao assistente."""

    pergunta: str


@lru_cache(maxsize=1)
def obter_pipeline() -> RAGPipeline:
    """Mantém o pipeline RAG inicializado em memória entre chamadas quentes."""
    return RAGPipeline(vector_store=criar_vector_store())


@app.get("/api/status")
def obter_status() -> dict:
    """Retorna os documentos atualmente indexados no banco vetorial."""
    try:
        pipeline = obter_pipeline()
        documentos = pipeline.vector_store.listar_documentos()
        return {
            "documentos": documentos,
            "total_documentos": len(documentos),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/upload")
async def enviar_pdfs(arquivos: list[UploadFile] = File(...)) -> dict:
    """Recebe PDFs, extrai texto em /tmp e indexa no banco vetorial."""
    if not arquivos:
        raise HTTPException(status_code=400, detail="Nenhum arquivo enviado.")

    pipeline = obter_pipeline()
    adicionados: list[str] = []

    with tempfile.TemporaryDirectory() as pasta_temp:
        for arquivo in arquivos:
            nome_seguro = Path(arquivo.filename or "documento.pdf").name
            if not nome_seguro.lower().endswith(".pdf"):
                raise HTTPException(
                    status_code=400,
                    detail=f"O arquivo '{nome_seguro}' não é um PDF válido.",
                )

            conteudo = await arquivo.read()
            if len(conteudo) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=400,
                    detail=f"O arquivo '{nome_seguro}' excede o limite de 20 MB.",
                )

            caminho_temp = Path(pasta_temp) / nome_seguro
            caminho_temp.write_bytes(conteudo)

            try:
                pipeline.indexar_pdf(caminho_temp)
                adicionados.append(nome_seguro)
            except PDFIngestionError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    documentos = pipeline.vector_store.listar_documentos()
    return {
        "adicionados": adicionados,
        "documentos": documentos,
        "total_documentos": len(documentos),
    }


@app.post("/api/perguntar")
def perguntar(payload: PerguntaPayload) -> dict:
    """Responde uma pergunta com base nos PDFs indexados."""
    texto_pergunta = payload.pergunta.strip()
    if not texto_pergunta:
        raise HTTPException(status_code=400, detail="A pergunta não pode estar vazia.")

    pipeline = obter_pipeline()
    if pipeline.vector_store.contar() == 0:
        raise HTTPException(
            status_code=400,
            detail="Nenhum documento carregado ainda. Envie um PDF antes de perguntar.",
        )

    try:
        resposta = pipeline.responder(texto_pergunta)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "resposta": resposta.answer,
        "fontes": [
            {
                "pagina": fonte.page,
                "relevancia": fonte.score,
                "trecho": fonte.text,
            }
            for fonte in resposta.sources
        ],
    }
