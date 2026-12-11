"""Avaliação automática do pipeline RAG usando data/perguntas.csv."""

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import re
import time
import unicodedata

from config import CHUNK_OVERLAP, CHUNK_SIZE, settings
from rag import LLMServiceError, NOT_FOUND_MESSAGE, RAGPipeline
from vector_store import criar_vector_store


@dataclass(frozen=True)
class EvaluationRow:
    """Resultado detalhado da avaliação de uma pergunta."""

    documento_esperado: str
    pagina_esperada: int
    pergunta: str
    resposta_esperada: str
    resposta_obtida: str
    fontes_recuperadas: str
    acerto_recuperacao: str
    acerto_resposta: str
    acerto_recusa: str


@dataclass(frozen=True)
class EvaluationSummary:
    """Resumo quantitativo de uma execução de avaliação."""

    total_perguntas: int
    respondiveis: int
    acertos_recuperacao: int
    taxa_recuperacao: float
    acertos_resposta: int
    taxa_resposta: float
    total_recusas: int
    acertos_recusa: int
    taxa_recusa: float


def normalizar_texto(texto: str) -> str:
    """Normaliza acentos, caixa e separador decimal (vírgula -> ponto) para comparação."""
    decomposto = unicodedata.normalize("NFKD", texto)
    sem_acentos = "".join(ch for ch in decomposto if not unicodedata.combining(ch))
    minusculo = sem_acentos.lower()
    numeros_unificados = re.sub(r"(\d),(\d)", r"\1.\2", minusculo)
    return re.sub(r"\s+", " ", numeros_unificados).strip()


def _acerto_recuperacao(
    documento_esperado: str,
    pagina_esperada: int,
    fontes: list,
) -> bool:
    """Verifica se o par (documento, página) esperado está entre os trechos recuperados."""
    return any(
        src.document == documento_esperado and src.page == pagina_esperada
        for src in fontes
    )


def _acerto_resposta(resposta_esperada: str, resposta_obtida: str) -> bool:
    """Verifica se a resposta esperada aparece na resposta obtida após normalização."""
    norm_esperada = normalizar_texto(resposta_esperada)
    norm_obtida = normalizar_texto(resposta_obtida)
    return bool(norm_esperada) and norm_esperada in norm_obtida


def _acerto_recusa(resposta_obtida: str) -> bool:
    """Verifica se o sistema recusou responder conforme a regra do prompt."""
    return normalizar_texto(NOT_FOUND_MESSAGE) in normalizar_texto(resposta_obtida)


def executar_avaliacao(
    caminho_perguntas: Path = settings.questions_csv_path,
    caminho_saida: Path = settings.evaluation_output_path,
    reindexar: bool = False,
    tamanho_chunk: int = CHUNK_SIZE,
    sobreposicao: int = CHUNK_OVERLAP,
    top_k: int = settings.top_k,
    atraso_segundos: float = 4.5,
    salvar_csv: bool = True,
    silencioso: bool = False,
    provedor_store: str | None = None,
) -> EvaluationSummary:
    """Executa todas as perguntas do CSV no pipeline e retorna o resumo de métricas."""
    if not caminho_perguntas.exists():
        raise FileNotFoundError(f"Arquivo de perguntas não encontrado: {caminho_perguntas}")

    pipeline = RAGPipeline(vector_store=criar_vector_store(provedor_store))
    if reindexar or pipeline.vector_store.contar() == 0:
        if not silencioso:
            print(
                f"Indexando PDFs de data/pdfs/ (CHUNK_SIZE={tamanho_chunk}, OVERLAP={sobreposicao})..."
            )
        total_chunks = pipeline.indexar_diretorio(
            limpar_existente=True,
            tamanho_chunk=tamanho_chunk,
            sobreposicao=sobreposicao,
        )
        if not silencioso:
            print(f"Total de chunks indexados: {total_chunks}\n")

    with caminho_perguntas.open("r", encoding="utf-8-sig", newline="") as arquivo:
        perguntas = list(csv.DictReader(arquivo))

    if not perguntas:
        raise ValueError("O arquivo data/perguntas.csv está vazio.")

    resultados: list[EvaluationRow] = []
    respondiveis_total = 0
    acertos_recuperacao = 0
    acertos_resposta = 0
    recusas_total = 0
    acertos_recusa = 0

    for idx, linha in enumerate(perguntas, start=1):
        doc_esperado = linha["documento"].strip()
        pergunta = linha["pergunta"].strip()
        resp_esperada = linha["resposta_esperada"].strip()
        pag_esperada = int(linha["pagina_esperada"].strip())

        if idx > 1 and atraso_segundos > 0:
            time.sleep(atraso_segundos)

        for tentativa in range(3):
            try:
                resposta_rag = pipeline.responder(pergunta, top_k=top_k)
                break
            except LLMServiceError as exc:
                if "429" in str(exc) and tentativa < 2:
                    if not silencioso:
                        print("Rate limit (429) atingido; aguardando 40s para tentar novamente...")
                    time.sleep(40)
                else:
                    raise

        resumo_fontes = " | ".join(
            f"{src.document}:p.{src.page}({src.score:.2f})"
            for src in resposta_rag.sources
        )

        if pag_esperada == 0:
            recusas_total += 1
            recusa_ok = _acerto_recusa(resposta_rag.answer)
            if recusa_ok:
                acertos_recusa += 1

            linha_avaliacao = EvaluationRow(
                documento_esperado=doc_esperado,
                pagina_esperada=pag_esperada,
                pergunta=pergunta,
                resposta_esperada=resp_esperada,
                resposta_obtida=resposta_rag.answer,
                fontes_recuperadas=resumo_fontes,
                acerto_recuperacao="N/A",
                acerto_resposta="N/A",
                acerto_recusa="SIM" if recusa_ok else "NAO",
            )
        else:
            respondiveis_total += 1
            rec_ok = _acerto_recuperacao(doc_esperado, pag_esperada, resposta_rag.sources)
            resp_ok = _acerto_resposta(resp_esperada, resposta_rag.answer)
            if rec_ok:
                acertos_recuperacao += 1
            if resp_ok:
                acertos_resposta += 1

            linha_avaliacao = EvaluationRow(
                documento_esperado=doc_esperado,
                pagina_esperada=pag_esperada,
                pergunta=pergunta,
                resposta_esperada=resp_esperada,
                resposta_obtida=resposta_rag.answer,
                fontes_recuperadas=resumo_fontes,
                acerto_recuperacao="SIM" if rec_ok else "NAO",
                acerto_resposta="SIM" if resp_ok else "NAO",
                acerto_recusa="N/A",
            )

        resultados.append(linha_avaliacao)
        if not silencioso:
            print(f"[{idx}/{len(perguntas)}] {pergunta}")

    if salvar_csv:
        campos = list(EvaluationRow.__dataclass_fields__.keys())
        with caminho_saida.open("w", encoding="utf-8-sig", newline="") as arq_saida:
            escritor = csv.DictWriter(arq_saida, fieldnames=campos)
            escritor.writeheader()
            for item in resultados:
                escritor.writerow(asdict(item))

    taxa_rec = (acertos_recuperacao / respondiveis_total * 100) if respondiveis_total else 0.0
    taxa_resp = (acertos_resposta / respondiveis_total * 100) if respondiveis_total else 0.0
    taxa_recusa = (acertos_recusa / recusas_total * 100) if recusas_total else 0.0

    if not silencioso:
        print("\n=== RESUMO DA AVALIAÇÃO ===")
        print(f"Total de perguntas: {len(perguntas)}")
        print(f"Perguntas respondíveis: {respondiveis_total}")
        print(
            f"Taxa de acerto da recuperação (top-{top_k}): "
            f"{acertos_recuperacao}/{respondiveis_total} ({taxa_rec:.1f}%)"
        )
        print(f"Taxa de respostas corretas: {acertos_resposta}/{respondiveis_total} ({taxa_resp:.1f}%)")
        print(f"Taxa de recusa correta: {acertos_recusa}/{recusas_total} ({taxa_recusa:.1f}%)")
        if salvar_csv:
            print(f"Resultados detalhados salvos em: {caminho_saida.name}")

    return EvaluationSummary(
        total_perguntas=len(perguntas),
        respondiveis=respondiveis_total,
        acertos_recuperacao=acertos_recuperacao,
        taxa_recuperacao=taxa_rec,
        acertos_resposta=acertos_resposta,
        taxa_resposta=taxa_resp,
        total_recusas=recusas_total,
        acertos_recusa=acertos_recusa,
        taxa_recusa=taxa_recusa,
    )


def principal() -> None:
    """Ponto de entrada CLI para rodar a avaliação."""
    parser = argparse.ArgumentParser(description="Avaliação automática do pipeline RAG.")
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Reindexa os PDFs de data/pdfs/ antes de rodar as perguntas.",
    )
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--top-k", type=int, default=settings.top_k)
    parser.add_argument(
        "--store",
        choices=["chroma", "supabase"],
        default=None,
        help="Sobrescreve STORE_PROVIDER para a avaliação.",
    )
    args = parser.parse_args()
    executar_avaliacao(
        reindexar=args.reindex,
        tamanho_chunk=args.chunk_size,
        sobreposicao=args.overlap,
        top_k=args.top_k,
        provedor_store=args.store,
    )


if __name__ == "__main__":
    principal()
