# Assistente RAG para Documentos PDF

Chatbot de perguntas e respostas baseado em documentos PDF, com **citação obrigatória da página** (`[página X]`) e **recusa explícita** quando a informação não existe nos arquivos indexados.

**Repositório:** [saboia-ia/assistente-rag-pdf](https://github.com/saboia-ia/assistente-rag-pdf)  
**Autor:** Guilherme Saboia ([@saboia-ia](https://github.com/saboia-ia))

---

## Problema

Em ambientes acadêmicos e corporativos, informações importantes ficam espalhadas em manuais e regulamentos extensos em PDF. Buscar manualmente é lento, e usar um LLM puro sem contexto gera alucinações e respostas sem rastreabilidade.

Este projeto resolve esse problema com **RAG (Retrieval-Augmented Generation)**: recupera os trechos mais relevantes dos PDFs locais, envia apenas esse contexto ao modelo LLM (Google Gemini `gemini-3.5-flash-lite`) e exige citação de documento e página em cada afirmação.

---

## Arquitetura

```text
+-------------------+       +--------------------+       +---------------------+
|  PDFs em          | ----> |   ingestion.py     | ----> |   embeddings.py     |
|  data/pdfs/       |       |  (PyMuPDF + limpa  |       |  (MiniLM-L12-v2     |
+-------------------+       |   rodapé + chunks) |       |   local, 128 tok.)  |
                            +--------------------+       +---------------------+
                                                                    |
                                                                    v
+-------------------+       +--------------------+       +-------------------------+
|  app.py           | <---> |      rag.py        | <---> |     vector_store.py     |
|  (Streamlit UI    |       |  (Top-k + prompt   |       |  (ABC VectorStore       |
|   + upload + chat)|       |   estrito + Gemini)|       |   Chroma / Supabase)    |
+-------------------+       +--------------------+       +-------------------------+
                                      ^
                                      |
                            +--------------------+
                            |   evaluation.py    |
                            | (data/perguntas.csv|
                            |  -> métricas CSV)  |
                            +--------------------+
```

### Decisões técnicas principais
- **Chunks de ~120 tokens (`CHUNK_SIZE = 120`, `CHUNK_OVERLAP = 20`):** O modelo `paraphrase-multilingual-MiniLM-L12-v2` possui limite de ~128 tokens por entrada; chunks maiores seriam truncados silenciosamente no embedding. Os parâmetros ficam configuráveis em `config.py` para experimentos.
- **Interface `VectorStore` desacoplada:** Tanto `ChromaStore` (local) quanto `SupabaseStore` (Postgres + `pgvector` com índice HNSW e RLS) implementam a mesma classe abstrata (`ABC`), selecionados via `STORE_PROVIDER` no `.env` sem alterar `ingestion.py`, `embeddings.py` ou `rag.py`.
- **Recusa determinística:** Se o contexto não trouxer base suficiente, o prompt instrui o modelo a responder exatamente `"Não encontrei isso nos documentos."`.

---

## Como rodar

### 1. Clonar o repositório e criar o ambiente virtual (Windows PowerShell)
```powershell
git clone https://github.com/saboia-ia/assistente-rag-pdf.git
cd assistente-rag-pdf
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-local.txt
```
*(Para deploy na Vercel, o arquivo `requirements.txt` mantém apenas as dependências leves de produção: FastAPI + PyMuPDF + Google GenAI + Supabase.)*

### 2. Configurar variáveis de ambiente
```powershell
Copy-Item .env.example .env
```
Edite o arquivo `.env` e preencha sua `GEMINI_API_KEY`.  
Para usar o banco remoto no Supabase em vez do ChromaDB local, defina também `STORE_PROVIDER=supabase`, `SUPABASE_URL` e `SUPABASE_SERVICE_ROLE_KEY`.

### 3. Executar a interface web (Streamlit)
```powershell
streamlit run app.py
```
Na barra lateral, clique em **"Indexar PDFs de data/pdfs/"** ou envie novos PDFs pelo uploader.

### 4. Rodar a avaliação automática
```powershell
python evaluation.py --reindex
```
O script gera o arquivo `resultados_avaliacao.csv` e imprime o resumo das métricas no terminal.

---

## Resultados da avaliação

Resultados obtidos ao executar `python evaluation.py --store chroma --reindex` sobre as 17 perguntas de `data/perguntas.csv` (`CHUNK_SIZE = 120`, `CHUNK_OVERLAP = 20`, `top_k = 4`, `gemini-3.5-flash-lite`):

| Armazenamento (`STORE_PROVIDER`) | Recuperação (top-4) | Respostas corretas | Recusa correta |
| :--- | :---: | :---: | :---: |
| `chroma` (ChromaDB local) | **16/16 (100.0%)** | **15/16 (93.8%)** | **1/1 (100.0%)** |
| `supabase` (pgvector + HNSW) | **16/16 (100.0%)** | **14/16 (87.5%)** | **1/1 (100.0%)** |

*Nota:* Ambos os bancos atingiram **100.0%** na recuperação (top-4) e **100.0%** na recusa correta, confirmando que a troca de armazenamento via `VectorStore` mantém a qualidade da busca sem alterar `ingestion.py`, `embeddings.py` ou `rag.py`. A diferença pontual de `15/16` vs `14/16` na comparação literal decorre de pequenas variações de pontuação/redação do LLM (ex.: `"R$ 1,50 por dia, por livro"` vs `"R$ 1,50 por dia por livro"`).

---

## Limitações conhecidas

- **PDFs escaneados (imagem):** O `ingestion.py` detecta e bloqueia com erro explícito (`ScannedPDFError`), mas não realiza OCR automaticamente.
- **Tabelas complexas e gráficos:** A extração via `PyMuPDF` foca em texto corrido; tabelas com layout complexo podem perder alinhamento.
- **Busca puramente semântica:** Ainda não utiliza busca híbrida (BM25 + vetorial) nem *reranking*, o que pode afetar buscas por códigos exatos ou siglas muito específicas.
- **Aproximação de tokens no chunking:** O corte usa conversão estimada (`1 palavra ≈ 1.35 tokens`) para evitar dependência de download do tokenizador na ingestão.

---

## Como usei IA neste projeto

- **Planejamento e arquitetura modular:** Usei IA como mentora para estruturar o pipeline em módulos independentes (`ingestion`, `embeddings`, `vector_store`, `rag`, `app`, `evaluation`) e definir o contrato `VectorStore` visando extensibilidade futura.
- **Boas práticas e revisão:** Validei decisões como o ajuste de `CHUNK_SIZE` para respeitar o limite de 128 tokens do `MiniLM-L12-v2`, remoção de rodapés repetitivos antes da vetorização e tratamento de falhas (PDFs vazios/escaneados e erros da API da Anthropic).
- **Compreensão e validação:** Cada módulo foi revisado e testado incrementalmente com os documentos de `data/pdfs/` e avaliado quantitativamente via `evaluation.py`.
