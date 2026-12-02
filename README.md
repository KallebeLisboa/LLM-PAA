# Projeto de Disciplina — PAA 2/2026 (UnB)
![UnB](https://github.com/user-attachments/assets/dfad9149-cb02-4821-8b15-1ed1b413db16)

**Sistema de Perguntas e Respostas com Busca Semântica e LLM Local (RAG)**

Este repositório reúne o código do projeto de **Projeto e Análise de Algoritmos (2/2026)**. O sistema responde perguntas em linguagem natural sobre **Medicina e Ciências da Saúde** usando **6.530.506 artigos do PubMed (`MedRAG/pubmed`, 10,2 GB de texto puro)**, comparando algoritmos de busca semântica e formatando a resposta com citação obrigatória (`PMID` + título) via LLM local.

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

## 📦 1. Onde baixar os Bancos e Vetores prontos (Google Drive)

Como o GitHub não suporta arquivos grandes (> 100 MB), os bancos SQLite e os vetores já processados estão disponíveis no link abaixo:

- **Amostra Leve (10.000 artigos):** _(recomendada para desenvolvimento e testes rápidos no seu PC)_
- **Base Completa (10,2 GB / 6.530.506 artigos):**
- **Resultados da Vetorização:**
  - Google Drive: `https://drive.google.com/drive/folders/1w6ol7FVonv32KxHI1a3Qq8dNEi3A-4pN?usp=sharing`

---

## ⚙️ 2. Como configurar o ambiente Python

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

## 🗂️ 3. Arquivos implementados 

| Arquivo                    | O que faz                                                                                                                                                                                                |
| :------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/download_datasets.py` | Baixa seletivamente os shards mais recentes do `MedRAG/pubmed` até atingir ~10,2 GB (~6,5M artigos).                                                                                                     |
| `src/clean_jsonl.py`       | Remove tags HTML/XML/MathML quebradas do PubMed preservando fórmulas (`p < 0.05`, `N = 65`), decodifica entidades e normaliza espaços em streaming ($O(1)$ RAM).                                         |
| `src/build_sqlite.py`      | Converte o `.jsonl` limpo em um banco SQLite (`articles`) com chave primária `doc_id` (Árvore B+, busca $O(\log N)$) e índice por `pmid`.                                                                |
| `src/build_indices.py`     | Treina o modelo **Word2Vec** em streaming, calcula os vetores normalizados **Word2Vec Average** e **Sentence Embeddings (`all-MiniLM-L6-v2`)** em `numpy.memmap`, e constrói os grafos **HNSW** (FAISS). |

### 📊 Números reais gerados

| Métrica                                                     |     Amostra (`10k`)     |    Base Completa (`10 GB`)     |
| :---------------------------------------------------------- | :---------------------: | :----------------------------: |
| **Total de artigos (`num_docs`)**                           |        `10.000`         |        **`6.530.506`**         |
| **Vocabulário Word2Vec**                                    |     `32.392` termos     |      **`776.189`** termos      |
| **Vetores `w2v_vectors.mmap` (`float32`, dim `100`)**       |        `3,9 MB`         |         **`2,5 GiB`**          |
| **Vetores `sbert_vectors.mmap` (`float32`, dim `384`)**     |         `15 MB`         |         **`9,4 GiB`**          |
| **Índice `hnsw_w2v.index` (`M=16`, `efConstruction=64`)**   |   `5,2 MB` (`0,31s`)    |         **`3,4 GiB`**          |
| **Índice `hnsw_sbert.index` (`M=16`, `efConstruction=64`)** | `17 MB` (`0,21s`, FP32) | **`5,6 GiB`** (`452,8s`, FP16) |

---

## 🔌 4. Contrato dos Dados 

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

---


## 5. Iniciar a API e o frontend

Na pasta raiz do projeto, com o ambiente virtual ativado, execute:

```bash
PUBMED_DB=data/pubmed_10gb.db PUBMED_INDICES=indices/indice_pubmed_10gb/ PYTHONPATH=src .venv/bin/uvicorn api:app --port 8000
```

Após iniciar o servidor, a aplicação estará disponível nos seguintes endereços:

Frontend: http://127.0.0.1:8000/chat

---
