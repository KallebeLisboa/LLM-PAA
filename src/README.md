<div align="center">

# Scripts e Execução

**Pipeline de Preparação de Dados, Indexação HNSW, Benchmarks e API RAG**

[README principal](../README.md) · [Estrutura](#1-estrutura) · [Preparação dos Dados](#2-reproduzir-o-pipeline-de-preparação-opcional) · [Benchmarks e Consultas](#3-executar-os-benchmarks-e-perguntas-avulsas) · [Regra doc_id](#4-regra-de-consistência-doc_id)

</div>

---

This is where all our code lives. This document maps the responsibilities of every module inside src/ and explains how to run the dataset preparation pipeline, comparative benchmarks, and standalone terminal queries.

> 💡 **Para apresentação geral, download dos dados prontos no Google Drive e execução da interface web (`/chat`), consulte o [README principal](../README.md).**

---

## Fluxo do Sistema

A animação abaixo acompanha uma pergunta passando pelos módulos do `src/` em tempo real: interface, API, orquestração RAG, busca HNSW, SQLite e LLM local, até a resposta com citações:

<div align="center">
  <img src="../docs/assets/scripts_fluxo.gif" alt="Pergunta percorrendo os módulos do src/ até a resposta com citações" width="85%">
</div>

---

## 1. Estrutura

Os caminhos abaixo são relativos à raiz do repositório:

| Caminho                        | Responsabilidade                                                                                                                               |
| :----------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------- |
| **`src/download_datasets.py`** | Baixa seletivamente os shards mais recentes do conjunto `MedRAG/pubmed` até atingir ~10,2 GB (~6,53M de artigos).                              |
| **`src/clean_jsonl.py`**       | Remove tags HTML/XML/MathML quebradas em streaming ($O(1)$ de RAM), preservando fórmulas (`p < 0.05`) e espaços.                               |
| **`src/build_sqlite.py`**      | Converte o `.jsonl` limpo no banco SQLite (`articles`), atribuindo `doc_id` sequencial (`0` a $N-1$) como chave primária (Árvore B+).          |
| **`src/build_indices.py`**     | Treina o **Word2Vec**, calcula vetores normalizados em $L_2$ (`Word2Vec` 100d e `SBERT` 384d) em `numpy.memmap` e constrói os grafos **HNSW**. |
| **`src/search_benchmark.py`**  | Compara os 4 métodos de busca (tempo, speedup, escala e `Recall@5`), gerando relatórios e gráficos.                                            |
| **`src/rag_llm.py`**           | Orquestra o pipeline RAG: traduz a pergunta (se em PT-BR), busca os artigos, monta o contexto enxuto, chama o Ollama e valida as citações.     |
| **`src/api.py`**               | Servidor **FastAPI** com cache em memória dos modelos e entrega do frontend em `/chat`.                                                        |
| **`src/static/`**              | Interface web do chatbot (`index.html`, `style.css`, `script.js` e ícones).                                                                    |

### Pastas auxiliares e documentação relacionada

| Caminho                                     | Conteúdo                                                                           |
| :------------------------------------------ | :--------------------------------------------------------------------------------- |
| `data/`                                     | Bancos SQLite (`pubmed_10k_sample.db` e `pubmed_10gb.db`).                         |
| `indices/`                                  | Pastas com matrizes `.mmap`, índices `.index`, `word2vec.model` e `metadata.json`. |
| `results/sample_10k/`                       | Métricas, relatórios e gráficos da amostra de 10 mil artigos.                      |
| `results/full_10gb/`                        | Métricas, relatórios e gráficos da base completa (6,53M de artigos).               |
| [`results/README.md`](../results/README.md) | Metodologia detalhada e visualização dos gráficos gerados.                         |
| [`docs/README.md`](../docs/README.md)       | Documentação técnica sobre **Otimizações de Desempenho e Memória em 10 GB**.       |

---

## 2. Reproduzir o Pipeline de Preparação (Opcional)

> Se você já baixou os bancos e índices prontos do [Google Drive do projeto](https://drive.google.com/drive/folders/1w6ol7FVonv32KxHI1a3Qq8dNEi3A-4pN?usp=sharing), **pule esta etapa** e vá direto para os benchmarks.

Para reconstruir toda a base de 10 GB do zero, execute na raiz do repositório nesta ordem:

```bash
# 1. Baixar os shards (~10,2 GB)
python src/download_datasets.py

# 2. Limpar tags HTML/XML/MathML
python src/clean_jsonl.py \
  --input pubmed_10gb.jsonl \
  --output data/pubmed_10gb_clean.jsonl

# 3. Criar o banco SQLite (gera doc_id sincronizado com os vetores)
python src/build_sqlite.py \
  --input data/pubmed_10gb_clean.jsonl \
  --db data/pubmed_10gb.db

# 4. Gerar vetores (.mmap) e índices HNSW (usa GPU automaticamente se disponível)
python src/build_indices.py \
  --db data/pubmed_10gb.db \
  --out indices/indice_pubmed_10gb
```

---

## 3. Executar os Benchmarks e Perguntas Avulsas

Todos os comandos abaixo devem ser executados a partir da **raiz do repositório**, com o ambiente virtual `.venv` ativado.

### A) Execução completa dos benchmarks

Atualize os trechos marcados com `<...>` informando o diretório local onde os arquivos baixados do Google Drive foram armazenados.

**Linux / macOS:**

```bash
python src/search_benchmark.py \
    --db "<CAMINHO_PARA_O_BANCO.db>" \
    --indices "<PASTA_DOS_INDICES>" \
    --efs 16 32 64 128 256 \
    --saida "<PASTA_DE_SAIDA>"
```

Caso queira confrontar o desempenho da base completa de 10 GB com o da amostra de 10k, inclua o parâmetro `--ref-10k "<CAMINHO_PARA_metricas.json>"` apontando para o arquivo JSON gerado na amostra.

> **Valores de `--efs` usados nos resultados publicados:** a amostra de 10k (`results/sample_10k`) foi gerada com `--efs 16 32 64 128 256`, e a base completa (`results/full_10gb`) com `--efs 16 64 128` (valor padrão do script). Use esses mesmos valores para reproduzir as tabelas.

**Windows PowerShell:**

```powershell
# 1) Amostra reduzida (10k): armazena os resultados em results\sample_10k
python src/search_benchmark.py `
    --db "data\pubmed_10k_sample.db" `
    --indices "indices\indice_pubmed_10k" `
    --efs 16 32 64 128 256 `
    --saida "results\sample_10k"

# 2) Base completa (10 GB): compara com os dados de 10k e exporta para results\full_10gb
python src/search_benchmark.py `
    --db "10gb dados\Arquivo em Sqlite\pubmed_10gb.db" `
    --indices "10gb dados\Resultado_da_Vetorizacao" `
    --efs 16 64 128 `
    --ref-10k "results\sample_10k\metricas.json" `
    --saida "results\full_10gb"
```

### B) Testes individuais via linha de comando

**Linux / macOS:**

```bash
python src/search_benchmark.py \
    --db "data/pubmed_10k_sample.db" \
    --indices "indices/indice_pubmed_10k" \
    --efs 64 \
    --pergunta "What are the cardiovascular risks associated with chronic kidney disease?" \
    --saida "results/teste"
```

**Windows PowerShell:**

```powershell
python src/search_benchmark.py `
    --db "data\pubmed_10k_sample.db" `
    --indices "indices\indice_pubmed_10k" `
    --efs 64 `
    --pergunta "What are the cardiovascular risks associated with chronic kidney disease?" `
    --saida "results\teste"
```

> Também é possível passar um arquivo `.txt` contendo uma pergunta em inglês por linha usando o parâmetro `--perguntas arquivo.txt`.

<details>
<summary><b> Ver perguntas biomédicas de exemplo para teste</b></summary>

- `How does chronic sleep deprivation affect insulin resistance and type 2 diabetes risk?`
- `What are the neuroprotective mechanisms of regular aerobic exercise against Alzheimer's disease?`
- `Which biomarkers predict early acute kidney injury after cardiac surgery?`
- `How do immune checkpoint inhibitors cause myocarditis in cancer patients?`
- `What is the efficacy of monoclonal antibodies in treating severe asthma?`
</details>

### Saídas geradas em `--saida`

- `relatorio.txt` / `relatorio_10gb.txt` — Tabela de tempos, speedup, `Recall@5` e artigos recuperados.
- `metricas.json` / `metricas_10gb.json` — Métricas estruturadas para comparação entre execuções.
- `artigos_encontrados*.json` — Top-5 recuperado por cada método para cada pergunta.
- `grafico_*.png` — Gráficos comparativos de latência, fases da consulta, curva `efSearch` e escalabilidade.

---

## 4. Regra de Consistência (`doc_id`)

Toda a arquitetura depende da correspondência exata **1-para-1** entre a chave primária `doc_id` (`0` até `num_docs - 1`) no SQLite e a linha correspondente nas matrizes `.mmap` e nos índices FAISS (`hnsw_w2v.index` e `hnsw_sbert.index`).

> **Atenção:** Caso o banco SQLite seja reconstruído com uma ordenação diferente dos artigos, os vetores e índices HNSW **devem ser gerados novamente** com `build_indices.py` para evitar que os `doc_id`s retornados apontem para artigos errados.

---

<div align="center">

[Voltar ao README principal](../README.md) · [Ver Resultados](../results/README.md) · [Ver Otimizações](../docs/README.md)

</div>
