"""Ingestão de PDFs: extração de texto, limpeza de rodapé e chunking."""

from dataclasses import dataclass
from pathlib import Path
import re

import fitz  # PyMuPDF

from config import CHUNK_OVERLAP, CHUNK_SIZE, settings

# Em português, 1 palavra equivale em média a ~1.35 tokens no tokenizer multilíngue.
TOKENS_PER_WORD_ESTIMATE = 1.35

_PAGE_FOOTER_RE = re.compile(
    r"^.*?\b(?:p[aá]gina|pag\.?|p\.)\s*\d+(?:\s*(?:de|/)\s*\d+)?\s*$",
    re.IGNORECASE,
)
_ONLY_NUMBER_RE = re.compile(r"^\d{1,4}$")


class PDFIngestionError(ValueError):
    """Erro base para falhas na leitura de arquivos PDF."""


class EmptyPDFError(PDFIngestionError):
    """Levantada quando o PDF está vazio ou não possui páginas."""


class ScannedPDFError(PDFIngestionError):
    """Levantada quando o PDF não contém texto selecionável (ex.: escaneado)."""


@dataclass(frozen=True)
class DocumentChunk:
    """Representa um trecho de texto extraído de um PDF com seus metadados."""

    text: str
    document: str
    page: int
    chunk_index: int


def _limpar_texto_pagina(texto_bruto: str) -> str:
    """Remove rodapés com numeração de página e normaliza espaços do texto."""
    linhas = [linha.strip() for linha in texto_bruto.splitlines()]
    nao_vazias = [linha for linha in linhas if linha]

    if not nao_vazias:
        return ""

    if _PAGE_FOOTER_RE.match(nao_vazias[-1]) or _ONLY_NUMBER_RE.match(nao_vazias[-1]):
        nao_vazias.pop()

    linhas_limpas = [linha for linha in nao_vazias if not _PAGE_FOOTER_RE.match(linha)]
    texto = " ".join(linhas_limpas)
    return re.sub(r"\s+", " ", texto).strip()


def _tokens_para_palavras(tokens: int) -> int:
    """Converte quantidade aproximada de tokens em número de palavras."""
    return max(1, int(tokens / TOKENS_PER_WORD_ESTIMATE))


def dividir_em_chunks(
    texto: str,
    tamanho_chunk: int = CHUNK_SIZE,
    sobreposicao: int = CHUNK_OVERLAP,
) -> list[str]:
    """Divide um texto em chunks por tamanho aproximado em tokens com sobreposição."""
    if tamanho_chunk <= 0:
        raise ValueError("tamanho_chunk deve ser maior que zero.")
    if sobreposicao < 0 or sobreposicao >= tamanho_chunk:
        raise ValueError("sobreposicao deve ser >= 0 e menor que tamanho_chunk.")

    palavras = texto.split()
    if not palavras:
        return []

    max_palavras = _tokens_para_palavras(tamanho_chunk)
    palavras_sobreposicao = min(_tokens_para_palavras(sobreposicao), max_palavras - 1)
    passo = max(1, max_palavras - palavras_sobreposicao)

    chunks: list[str] = []
    for inicio in range(0, len(palavras), passo):
        fatia = palavras[inicio : inicio + max_palavras]
        chunks.append(" ".join(fatia))
        if inicio + max_palavras >= len(palavras):
            break

    return chunks


def ingerir_pdf(
    caminho_pdf: Path,
    tamanho_chunk: int = CHUNK_SIZE,
    sobreposicao: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Extrai, limpa e divide em chunks todas as páginas de um único PDF."""
    if not caminho_pdf.exists():
        raise FileNotFoundError(f"Arquivo PDF não encontrado: {caminho_pdf}")
    if caminho_pdf.stat().st_size == 0:
        raise EmptyPDFError(f"O arquivo '{caminho_pdf.name}' está vazio (0 bytes).")

    try:
        doc = fitz.open(caminho_pdf)
    except Exception as exc:
        raise PDFIngestionError(f"Não foi possível abrir '{caminho_pdf.name}': {exc}") from exc

    with doc:
        if doc.page_count == 0:
            raise EmptyPDFError(f"O arquivo '{caminho_pdf.name}' não possui páginas.")

        chunks: list[DocumentChunk] = []
        possui_texto = False
        indice_global = 0

        for idx_pagina in range(doc.page_count):
            texto_bruto = doc[idx_pagina].get_text("text") or ""
            texto_limpo = _limpar_texto_pagina(texto_bruto)
            if not texto_limpo:
                continue

            possui_texto = True
            for trecho in dividir_em_chunks(
                texto_limpo,
                tamanho_chunk=tamanho_chunk,
                sobreposicao=sobreposicao,
            ):
                chunks.append(
                    DocumentChunk(
                        text=trecho,
                        document=caminho_pdf.name,
                        page=idx_pagina + 1,
                        chunk_index=indice_global,
                    )
                )
                indice_global += 1

    if not possui_texto:
        raise ScannedPDFError(
            f"O arquivo '{caminho_pdf.name}' não contém texto selecionável "
            "(pode ser um PDF escaneado sem OCR)."
        )

    return chunks


def ingerir_diretorio(
    diretorio_pdfs: Path = settings.pdfs_dir,
    tamanho_chunk: int = CHUNK_SIZE,
    sobreposicao: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Processa todos os arquivos PDF de um diretório em ordem alfabética."""
    if not diretorio_pdfs.exists():
        raise FileNotFoundError(f"Diretório de PDFs não encontrado: {diretorio_pdfs}")

    arquivos_pdf = sorted(diretorio_pdfs.glob("*.pdf"))
    if not arquivos_pdf:
        raise FileNotFoundError(f"Nenhum arquivo PDF encontrado em: {diretorio_pdfs}")

    todos_chunks: list[DocumentChunk] = []
    for caminho_pdf in arquivos_pdf:
        todos_chunks.extend(
            ingerir_pdf(
                caminho_pdf,
                tamanho_chunk=tamanho_chunk,
                sobreposicao=sobreposicao,
            )
        )

    return todos_chunks
