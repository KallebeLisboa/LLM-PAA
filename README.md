<div align="center">

<img src="docs/assets/banner_chatbot.gif" alt="PubMed Assistant AI — busca semântica e RAG" width="100%">

<img src="https://github.com/user-attachments/assets/dfad9149-cb02-4821-8b15-1ed1b413db16" alt="Universidade de Brasília" width="150">

# PubMed Assistant AI

**Busca semântica e recuperação de artigos científicos com RAG e LLM local**

Projeto de **Projeto e Análise de Algoritmos (PAA — 2/2026)**  
Departamento de Ciência da Computação · Universidade de Brasília  
Professor: Jan Corrêa

[Sobre o projeto](#sistema-de-perguntas-e-respostas-com-busca-semântica-e-llm-local-rag) · [Funcionamento](#funcionamento-do-sistema) · [Estrutura](#estrutura) · [Dados e índices](#dados-e-índices) · [Execução](#iniciar-a-api-e-a-interface-web-chat) · [Resultados](#resultados) · [Otimizações](#otimizações-de-desempenho-e-memória)

</div>

---

## Desenvolvedores

- > **Name**: Gabriel de Castro Dias  
  > **Matrícula**: 211055432
- > **Name**: Kaillany Pereira Santos  
  > **Matrícula**: 211055488
- > **Name**: Luiz Otávio Damasceno Maciel  
  > **Matrícula**: 160134951
- > **Name**: Rian Kallebe da Silva Lisboa  
  > **Matrícula**: 242012000
- > **Name**: Suyanne Sara Miranda Silva  
  > **Matrícula**: 222006445

---

## Sistema de Perguntas e Respostas com Busca Semântica e LLM Local (RAG)

Este repositório reúne o código do projeto de **Projeto e Análise de Algoritmos (2/2026)**. O sistema responde perguntas em linguagem natural sobre **Medicina e Ciências da Saúde** usando **6.530.506 artigos do PubMed (`MedRAG/pubmed`, 10,2 GB de texto puro)**, comparando algoritmos de busca semântica e formatando a resposta com citação obrigatória (`PMID` + título) via LLM local.

## Funcionamento do sistema

O processamento pesado é feito previamente (offline). Durante uma pergunta, o sistema gera o vetor da consulta, recupera os artigos mais próximos e envia um contexto reduzido ao modelo local.
O diagrama abaixo resume as duas etapas. O fluxo detalhado está no [src/README.md](src/README.md).

```mermaid
flowchart LR
    A[Dados PubMed] --> B[Limpeza] --> C[(SQLite)]
    B --> D[Vetores + HNSW]
    E[Pergunta] --> F[SBERT] --> G[HNSW]
    G --> C --> H[Ollama] --> I[Resposta]
```

## Estrutura

A relação dos arquivos e suas responsabilidades está no **[src/README.md](src/README.md#1-organização-do-código)**. Lá também está explicado o funcionamento da execução dos scripts de preparação dos dados, dos benchmarks e dos testes de perguntas pelo terminal. Assim, este README fica concentrado na apresentação do projeto e na execução da aplicação web.

## Dados e índices

O GitHub não suporta arquivos grandes (> 100 MB). Os bancos SQLite e os vetores já processados estão disponíveis na pasta abaixo:

- **Pasta no Google Drive:** <https://drive.google.com/drive/folders/1w6ol7FVonv32KxHI1a3Qq8dNEi3A-4pN?usp=sharing>
  - **Amostra leve (10.000 artigos)** — recomendada para desenvolvimento e testes rápidos.
  - **Base completa (10,2 GB / 6.530.506 artigos)**.
  - **Resultados da vetorização** (vetores `.mmap` e índices HNSW).

Depois de baixar, organize os arquivos assim (são esses os caminhos que o `rag_llm.py` procura por padrão):

```
data/
├── pubmed_10k_sample.db
└── pubmed_10gb.db
indices/
├── indice_pubmed_10k/        ← word2vec.model, *_vectors.mmap, hnsw_*.index, metadata.json
└── indice_pubmed_10gb/
```

> Para começar e testar a aplicação, prefira a amostra de 10 mil artigos. A base completa requer mais memória RAM.

### Contrato dos dados

Todo o grupo trabalha sobre o mesmo padrão de `doc_id` (`0` até `num_docs - 1`):

1. **Banco SQLite (`pubmed_10k_sample.db` ou `pubmed_10gb.db`):**
   ```sql
   -- Tabela: articles
   -- Colunas: doc_id (INTEGER PRIMARY KEY), orig_id (TEXT), pmid (TEXT), title (TEXT), content (TEXT)
   SELECT pmid, title, content FROM articles WHERE doc_id = ?;
   ```
2. **Matrizes de Vetores (`.mmap` — já normalizados L2, ou seja, produto interno = Similaridade de Cosseno!):**
   ```python
   import numpy as np
   # Para 10k: n = 10000 | Para 10GB: n = 6530506
   w2v_vecs   = np.memmap("w2v_vectors.mmap",   dtype=np.float32, mode="r", shape=(n, 100))
   sbert_vecs = np.memmap("sbert_vectors.mmap", dtype=np.float32, mode="r", shape=(n, 384))
   ```
3. **Índices HNSW (`FAISS`):**
   ```python
   import faiss
   index = faiss.read_index("hnsw_sbert.index", faiss.IO_FLAG_MMAP)
   index.hnsw.efSearch = 64
   scores, doc_ids = index.search(query_vector, k=5)
   ```

### Tamanhos gerados

| Item                                             |      Amostra (10k)       |      Base completa (10 GB)      |
| :----------------------------------------------- | :----------------------: | :-----------------------------: |
| Total de artigos (`num_docs`)                    |         `10.000`         |         **`6.530.506`**         |
| Vocabulário Word2Vec                             |     `32.392` termos      |      **`776.189`** termos       |
| `w2v_vectors.mmap` (`float32`, dim 100)          |         `3,9 MB`         |          **`2,5 GiB`**          |
| `sbert_vectors.mmap` (`float32`, dim 384)        |         `15 MB`          |          **`9,4 GiB`**          |
| `hnsw_w2v.index` (`M=16`, `efConstruction=64`)   |   `5,2 MB` (`0,31 s`)    |          **`3,4 GiB`**          |
| `hnsw_sbert.index` (`M=16`, `efConstruction=64`) | `17 MB` (`0,21 s`, FP32) | **`5,6 GiB`** (`452,8 s`, FP16) |

---

## ⚙️ Como configurar o ambiente Python

1. **Clone o repositório e crie o ambiente virtual:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Linux / macOS
   # .venv\Scripts\activate       # Windows
   ```

2. **Instale o PyTorch** (versão CPU é suficiente para rodar buscas/avaliação/interface):

   ```bash
   pip install --upgrade pip
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```

   _(Para GPU AMD no Linux com ROCm: `pip install torch --index-url https://download.pytorch.org/whl/rocm6.4`)_

3. **Instale as dependências do projeto:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Instale o Ollama caso não tenha:**
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ollama pull phi3:mini
   ```

---

### Iniciar a API e a Interface Web (`/chat`)

Na raiz do projeto, com o ambiente virtual ativo e o **Ollama rodando**:

```bash
# Base completa de 10 GB (para a amostra leve, troque 10gb por 10k_sample / 10k):
PUBMED_DB=data/pubmed_10gb.db \
PUBMED_INDICES=indices/indice_pubmed_10gb/ \
PYTHONPATH=src \
.venv/bin/uvicorn api:app --port 8000
```

- **Interface Web (Chatbot):** [`http://127.0.0.1:8000/chat`](http://127.0.0.1:8000/chat)
- **Endpoints da API:** `POST /perguntar` e `GET /modelos`

> **Proteção automática de RAM:** Se `PUBMED_DB` e `PUBMED_INDICES` forem omitidos, o sistema carrega os **10 GB** apenas se houver $\ge 7{,}5\text{ GiB}$ de RAM livre; caso contrário, seleciona automaticamente a **amostra de 10 mil artigos**.

## Resultados

Os testes foram realizados com **6.530.506 artigos do PubMed**. Na base completa, o HNSW realizou a busca vetorial em menos de 1 ms por consulta e manteve alta coincidência com a busca exata: **94% para Word2Vec** e **100% para Sentence Embeddings** (Recall@5, com `efSearch = 64`).

Esses resultados mostram que a busca aproximada reduz significativamente o tempo de recuperação, mantendo resultados próximos aos obtidos pelo método exato.

Os números completos, gráficos, metodologia e comparação entre os métodos estão no **[results/README.md](results/README.md)**. Os arquivos gerados pelos experimentos estão em [`results/full_10gb/`](results/full_10gb/).

## Otimizações de desempenho e memória

A documentação específica das decisões algorítmicas e de engenharia utilizadas para trabalhar com a base de 10 GB está em:

**[Otimizações de Desempenho e Memória na Busca Semântica em 10 GB](docs/README.md)**

Ela reúne a separação offline/online, normalização L2, HNSW, quantização FP16, `numpy.memmap`, recuperação no SQLite e redução do contexto enviado à LLM.

---

## 📄 Licença

Distribuído sob a licença descrita em [`LICENSE`](LICENSE).

---

<div align="center">

**Universidade de Brasília · PAA 2/2026**

</div>
