"""Interface Streamlit para o assistente RAG de documentos PDF."""

from pathlib import Path

import streamlit as st

from config import settings
from ingestion import PDFIngestionError
from rag import LLMServiceError, RAGPipeline
from vector_store import SearchResult, criar_vector_store

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

st.set_page_config(
    page_title="Assistente de Documentos PDF",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def obter_pipeline() -> RAGPipeline:
    """Mantém o pipeline e o modelo de embeddings em cache entre interações."""
    return RAGPipeline(vector_store=criar_vector_store())


def _exibir_fontes(fontes: list[SearchResult]) -> None:
    """Exibe os trechos recuperados que embasaram a resposta."""
    if not fontes:
        return

    with st.expander(f"Fontes consultadas ({len(fontes)} trechos)"):
        for idx, fonte in enumerate(fontes, start=1):
            st.markdown(
                f"**{idx}. Página {fonte.page}** "
                f"(relevância: `{fonte.score:.0%}`)"
            )
            st.caption(fonte.text)


def _salvar_pdf_enviado(arquivo_enviado) -> Path:
    """Salva o PDF enviado com nome seguro para indexação."""
    settings.pdfs_dir.mkdir(parents=True, exist_ok=True)
    nome_seguro = Path(arquivo_enviado.name).name
    caminho_destino = settings.pdfs_dir / nome_seguro
    caminho_destino.write_bytes(arquivo_enviado.getbuffer())
    return caminho_destino


def _aplicar_estilo_uploader_pt_br() -> None:
    """Traduz os textos padrão em inglês do componente st.file_uploader."""
    st.markdown(
        """
        <style>
        [data-testid="stFileUploaderDropzoneInstructions"] > div > span {
            font-size: 0;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > div > span::after {
            content: "Arraste e solte os PDFs aqui";
            font-size: 0.875rem;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > div > small {
            font-size: 0;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > div > small::after {
            content: "Limite de 20 MB por arquivo • PDF";
            font-size: 0.75rem;
        }
        [data-testid="stFileUploaderDropzone"] button {
            font-size: 0;
        }
        [data-testid="stFileUploaderDropzone"] button::after {
            content: "Selecionar arquivos";
            font-size: 0.875rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def principal() -> None:
    """Renderiza a barra lateral de documentos e o chat principal."""
    pipeline = obter_pipeline()
    _aplicar_estilo_uploader_pt_br()

    st.title("📚 Assistente de Documentos PDF")
    st.caption(
        "Faça perguntas sobre os seus PDFs e receba respostas com citação de documento e página."
    )

    lista_pdfs = (
        sorted(p.name for p in settings.pdfs_dir.glob("*.pdf"))
        if settings.pdfs_dir.exists()
        else []
    )

    with st.sidebar:
        st.header("Documentos")
        st.metric("Documentos carregados", len(lista_pdfs))

        if "sidebar_feedback" in st.session_state:
            tipo, msg_feedback = st.session_state.pop("sidebar_feedback")
            if tipo == "success":
                st.success(msg_feedback)
            else:
                st.error(msg_feedback)

        st.subheader("Enviar PDFs")
        arquivos_enviados = st.file_uploader(
            "Selecione um ou mais arquivos PDF",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if arquivos_enviados and st.button(
            "Adicionar documentos",
            use_container_width=True,
            type="primary",
        ):
            adicionados = []
            erros = []
            for arquivo in arquivos_enviados:
                if arquivo.size > MAX_UPLOAD_BYTES:
                    erros.append(f"'{arquivo.name}' excede o limite de 20 MB.")
                    continue

                caminho_salvo = _salvar_pdf_enviado(arquivo)
                with st.spinner(f"Lendo {caminho_salvo.name}..."):
                    try:
                        pipeline.indexar_pdf(caminho_salvo)
                        adicionados.append(caminho_salvo.name)
                    except PDFIngestionError as exc:
                        caminho_salvo.unlink(missing_ok=True)
                        erros.append(str(exc))

            if erros:
                st.error(" | ".join(erros))
            if adicionados:
                st.session_state["sidebar_feedback"] = (
                    "success",
                    "Pronto para uso: " + ", ".join(adicionados),
                )
                st.rerun()

        st.divider()
        st.markdown("**Documentos disponíveis:**")
        if lista_pdfs:
            for nome in lista_pdfs:
                st.markdown(f"- `{nome}`")
        else:
            st.caption("Nenhum documento enviado ainda.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                _exibir_fontes(msg["sources"])

    pergunta = st.chat_input("Faça uma pergunta sobre os documentos...")
    if not pergunta:
        return

    st.session_state.messages.append({"role": "user", "content": pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)

    with st.chat_message("assistant"):
        if pipeline.vector_store.contar() == 0:
            aviso = (
                "Nenhum documento carregado ainda. Envie um PDF na barra lateral "
                "antes de fazer uma pergunta."
            )
            st.warning(aviso)
            st.session_state.messages.append({"role": "assistant", "content": aviso})
            return

        with st.spinner("Consultando documentos..."):
            try:
                resposta_rag = pipeline.responder(pergunta)
            except (ValueError, LLMServiceError) as exc:
                st.error(str(exc))
                return

        st.markdown(resposta_rag.answer)
        _exibir_fontes(resposta_rag.sources)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": resposta_rag.answer,
                "sources": resposta_rag.sources,
            }
        )


if __name__ == "__main__":
    principal()
