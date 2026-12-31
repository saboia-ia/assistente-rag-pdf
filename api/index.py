"""API FastAPI para deploy serverless na Vercel."""

from collections import defaultdict
from functools import lru_cache
import os
from pathlib import Path
import sys
import tempfile
import time

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

MAX_UPLOAD_BYTES = 4 * 1024 * 1024  # 4 MB (limite seguro para Vercel Serverless)
MAX_PERGUNTAS_POR_JANELA = int(os.getenv("MAX_QUESTIONS_PER_VISITOR", "10"))
MAX_UPLOADS_POR_JANELA = int(os.getenv("MAX_UPLOADS_PER_VISITOR", "5"))
JANELA_SEGUNDOS = 3600  # 1 hora

_historico_perguntas: dict[str, list[float]] = defaultdict(list)
_historico_uploads: dict[str, list[float]] = defaultdict(list)

app = FastAPI(title="Assistente RAG para Documentos PDF")


class PerguntaPayload(BaseModel):
    """Corpo da requisição de pergunta ao assistente."""

    pergunta: str


@lru_cache(maxsize=1)
def obter_pipeline():
    """Mantém o pipeline RAG inicializado em memória entre chamadas quentes."""
    from rag import RAGPipeline
    from vector_store import criar_vector_store

    return RAGPipeline(vector_store=criar_vector_store())


def _obter_ip_visitante(request: Request) -> str:
    """Obtém o IP real do visitante considerando o cabeçalho proxy da Vercel."""
    encaminhado = request.headers.get("x-forwarded-for", "")
    if encaminhado:
        return encaminhado.split(",")[0].strip()
    return request.client.host if request.client else "desconhecido"


def _limpar_janela(registros: list[float], agora: float) -> list[float]:
    """Mantém apenas timestamps dentro da janela ativa."""
    limite = agora - JANELA_SEGUNDOS
    return [ts for ts in registros if ts > limite]


def _perguntas_restantes(ip: str) -> int:
    """Retorna quantas perguntas restam para o visitante na janela atual."""
    agora = time.time()
    _historico_perguntas[ip] = _limpar_janela(_historico_perguntas[ip], agora)
    return max(0, MAX_PERGUNTAS_POR_JANELA - len(_historico_perguntas[ip]))


def _registrar_acao(
    tabela: dict[str, list[float]],
    ip: str,
    limite: int,
    mensagem_erro: str,
) -> int:
    """Valida e registra uma ação por IP dentro da janela de tempo."""
    agora = time.time()
    tabela[ip] = _limpar_janela(tabela[ip], agora)
    if len(tabela[ip]) >= limite:
        raise HTTPException(status_code=429, detail=mensagem_erro)
    tabela[ip].append(agora)
    return max(0, limite - len(tabela[ip]))


@app.get("/")
def home() -> FileResponse:
    """Serve a interface web localmente (na Vercel, o vercel.json roteia /)."""
    return FileResponse(ROOT_DIR / "public" / "index.html")


@app.get("/api/health")
def health() -> dict:
    """Endpoint mínimo para confirmar que o FastAPI subiu na Vercel."""
    return {"status": "ok"}


@app.get("/api/status")
def obter_status(request: Request) -> dict:
    """Retorna documentos indexados e cota restante do visitante."""
    try:
        pipeline = obter_pipeline()
        documentos = pipeline.vector_store.listar_documentos()
        ip = _obter_ip_visitante(request)
        return {
            "documentos": documentos,
            "total_documentos": len(documentos),
            "perguntas_restantes": _perguntas_restantes(ip),
            "limite_perguntas": MAX_PERGUNTAS_POR_JANELA,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@app.post("/api/upload")
async def enviar_pdfs(
    request: Request,
    arquivos: list[UploadFile] = File(...),
) -> dict:
    """Recebe PDFs, extrai texto em /tmp e indexa no banco vetorial."""
    from ingestion import PDFIngestionError

    if not arquivos:
        raise HTTPException(status_code=400, detail="Nenhum arquivo enviado.")

    ip = _obter_ip_visitante(request)
    _registrar_acao(
        _historico_uploads,
        ip,
        MAX_UPLOADS_POR_JANELA,
        f"Limite de {MAX_UPLOADS_POR_JANELA} envios por hora atingido. Tente novamente mais tarde.",
    )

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
                    detail=f"O arquivo '{nome_seguro}' excede o limite de 4 MB.",
                )

            caminho_temp = Path(pasta_temp) / nome_seguro
            caminho_temp.write_bytes(conteudo)

            try:
                pipeline.indexar_pdf(caminho_temp)
                adicionados.append(nome_seguro)
            except (PDFIngestionError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    documentos = pipeline.vector_store.listar_documentos()
    return {
        "adicionados": adicionados,
        "documentos": documentos,
        "total_documentos": len(documentos),
    }


@app.delete("/api/documentos/{nome_documento}")
def remover_documento(nome_documento: str) -> dict:
    """Remove todos os trechos de um documento específico do banco vetorial."""
    nome_seguro = Path(nome_documento).name
    if not nome_seguro:
        raise HTTPException(status_code=400, detail="Nome de documento inválido.")

    pipeline = obter_pipeline()
    try:
        pipeline.vector_store.remover_documento(nome_seguro)
        documentos = pipeline.vector_store.listar_documentos()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    return {
        "removido": nome_seguro,
        "documentos": documentos,
        "total_documentos": len(documentos),
    }


@app.post("/api/perguntar")
def perguntar(request: Request, payload: PerguntaPayload) -> dict:
    """Responde uma pergunta com base nos PDFs indexados respeitando o limite por visitante."""
    from rag import LLMServiceError

    texto_pergunta = payload.pergunta.strip()
    if not texto_pergunta:
        raise HTTPException(status_code=400, detail="A pergunta não pode estar vazia.")

    pipeline = obter_pipeline()
    if pipeline.vector_store.contar() == 0:
        raise HTTPException(
            status_code=400,
            detail="Nenhum documento carregado ainda. Envie um PDF antes de perguntar.",
        )

    ip = _obter_ip_visitante(request)
    restantes = _registrar_acao(
        _historico_perguntas,
        ip,
        MAX_PERGUNTAS_POR_JANELA,
        f"Você atingiu o limite de {MAX_PERGUNTAS_POR_JANELA} perguntas por hora. Tente novamente mais tarde.",
    )

    try:
        resposta = pipeline.responder(texto_pergunta)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "resposta": resposta.answer,
        "perguntas_restantes": restantes,
        "limite_perguntas": MAX_PERGUNTAS_POR_JANELA,
        "fontes": [
            {
                "pagina": fonte.page,
                "relevancia": fonte.score,
                "trecho": fonte.text,
            }
            for fonte in resposta.sources
        ],
    }
