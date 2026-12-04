<div align="center">

<img src="https://github.com/user-attachments/assets/dfad9149-cb02-4821-8b15-1ed1b413db16" alt="Universidade de Brasília" width="140">

# Otimizações de Desempenho e Memória na Busca Semântica em 10 GB

**Projeto e Análise de Algoritmos (PAA — 2/2026)**

[Visão Geral](#1-visão-geral-do-ganho-de-latência) · [Offline vs. Online](#2-separação-entre-pré-processamento-offline-gpu-e-consulta-online) · [Normalização L2](#3-normalização-l2-antecipada-cosseno--produto-interno) · [HNSW FP16 & memmap](#4-grafo-hnsw-em-fp16-e-mapeamento-em-disco-memmap) · [SQLite B-tree](#5-recuperação-do-texto-original-no-sqlite) · [Cache & LLM](#6-cache-no-servidor-e-controle-do-contexto-na-llm-local) · [Resumo](#7-resumo-consolidado) · [Medições e Limitações](#8-observações-sobre-as-medições-e-limitações)

</div>

---

Este documento detalha as decisões algorítmicas, estruturas de dados e escolhas de hardware que permitiram consultar **6.530.506 artigos do PubMed** (`10,2 GiB` de texto puro) em cerca de **17 milissegundos** na etapa de recuperação semântica, mantendo o consumo de memória dentro do limite de um computador de **16 GB de RAM**.

> **Versão formal em PDF:** [`PAA_Doc.pdf`](../docs/PAA_Doc.pdf)
>
> Os números completos dos benchmarks e os gráficos estão em [`results/README.md`](../results/README.md). A relação dos scripts está em [`src/README.md`](../src/README.md).

---

## 1. Visão Geral do Ganho de Latência

A tabela abaixo resume o custo real por consulta medida na base completa de **10 GB (6,53 milhões de artigos)**, combinando todo o pipeline online:

| Etapa Online (por pergunta)                | Estrutura / Algoritmo                    |            Complexidade             |     Tempo Médio |
| :----------------------------------------- | :--------------------------------------- | :---------------------------------: | --------------: |
| **1. Vetorização da pergunta**             | SBERT (`all-MiniLM-L6-v2`) + norma $L_2$ |    $O(T^2 \cdot d)$ _(1 frase)_     |     `15,900 ms` |
| **2. Busca semântica (6,53M vetores)**     | FAISS HNSW em FP16 (`efSearch = 64`)     |    $O(\log N \cdot ef \cdot d)$     |      `0,944 ms` |
| **3. Recuperação de título, PMID e texto** | SQLite por `doc_id` (B-tree)             |         $O(k \cdot \log N)$         |      `0,480 ms` |
| **Subtotal da Recuperação (Etapas 1 a 3)** | **Pipeline de Busca Completo**           |        **Sublinear em $N$**         | **`17,324 ms`** |
| **4. Formatação da resposta com citações** | Ollama local (`phi3:mini` quantizado)    | $O(n^2 \cdot d)$ _(contexto curto)_ |  `~3,5 a 9,4 s` |

> **Observação sobre medições:** Os tempos acima refletem uma rodada completa do sistema online. Nos benchmarks isolados de busca vetorial ([`results/README.md`](../results/README.md)), com cache de sistema aquecido, o HNSW atingiu `0,318 ms` (SBERT) e `0,254 ms` (Word2Vec). Mais detalhes na [seção 8](#8-observações-sobre-as-medições-e-limitações).

---

## 2. Separação entre Pré-processamento Offline (GPU) e Consulta Online

O principal motivo da baixa latência durante o uso é que todo o processamento pesado sobre os `10,2 GiB` ocorre **uma única vez**, antes de o servidor entrar no ar (`src/build_indices.py`):

<div align="center">
  <img src="assets/pipeline.gif" alt="Fluxo offline de preparação dos dados e fluxo online de resposta" width="85%">
</div>

| Fase        | O que acontece                                                                           | Quando roda     | Custo                             |
| :---------- | :--------------------------------------------------------------------------------------- | :-------------- | :-------------------------------- |
| **Offline** | Download, limpeza, banco SQLite, vetorização (GPU) e construção dos grafos HNSW          | Uma única vez   | Fora do tempo de resposta         |
| **Online**  | Vetoriza a pergunta, navega no HNSW, lê os artigos no SQLite e pede a resposta ao Ollama | A cada pergunta | `~17 ms` de recuperação + geração |

- **Uso da GPU na vetorização:** Converter 6,53 milhões de sinopses em vetores densos de 384 dimensões com o modelo `all-MiniLM-L6-v2` em CPU levaria dezenas de horas. A etapa foi executada em uma GPU **AMD Radeon RX 6600M (8 GB de VRAM)** via **ROCm** utilizando meia precisão (**FP16**, 16 bits). Na amostra de 10.000 artigos, o tempo caiu de **~25 minutos na CPU para 41,5 segundos na GPU** (aceleração de **~35×**).
- **Custo mínimo na hora da pergunta:** Quando o usuário envia uma dúvida pelo `/chat` ou `/perguntar`, o sistema não reprocessa nenhum texto da base, apenas gera o vetor da pergunta enviada (1 frase curta), levando em média `15,9 ms` em CPU.

---

## 3. Normalização L2 Antecipada (Cosseno $\rightarrow$ Produto Interno)

A similaridade de cosseno entre dois vetores $u$ e $v$ é definida por:

$$\text{sim}(u, v) = \frac{u \cdot v}{\|u\| \cdot \|v\|}$$

Calcular normas euclidianas e divisões para milhões de vetores durante a consulta adicionaria milhões de operações em ponto flutuante desnecessárias. Durante a geração dos vetores (`normalize_embeddings=True` em `src/build_indices.py`), todos os embeddings da base são normalizados antecipadamente para norma unitária ($\|v\| = 1$), fazendo o mesmo com o vetor da consulta. Com isso, a similaridade de cosseno reduz-se diretamente ao **produto interno** $u \cdot v$ (apenas multiplicação e soma). É por isso que o índice HNSW usa `METRIC_INNER_PRODUCT`.

---

## 4. Grafo HNSW em FP16 e Mapeamento em Disco (`memmap`)

### 4.1 O custo da busca exata

Comparar o vetor da pergunta contra todos os 6.530.506 vetores de 384 dimensões na força bruta tem custo linear $O(N \cdot d)$, exigindo cerca de **2,5 bilhões de operações** por pergunta (`342,8 ms` com dados em cache na RAM ou `~10,6 s` lendo os `9,4 GiB` diretamente do SSD).

### 4.2 Navegação em grafo ($O(\log N \cdot d)$)

Utilizamos a estrutura **HNSW** (_Hierarchical Navigable Small World_) da biblioteca **FAISS**. Ela organiza os vetores em camadas hierárquicas semelhantes a uma _Skip List_: a busca começa nas camadas superiores (poucos vértices, saltos longos) e desce refinando a vizinhança local até a base, avaliando poucas centenas de candidatos em vez de 6,53 milhões. Na base de 10 GB, o tempo médio no pipeline completo caiu para `0,944 ms` (**~363× mais rápido** que a busca exata na mesma rodada), mantendo **100% de coincidência (`Recall@5`)** com os Sentence Embeddings.

| Parâmetro        | Valor | Efeito                                                                                       |
| :--------------- | :---: | :------------------------------------------------------------------------------------------- |
| `M`              | `16`  | Número de vizinhos por vértice; maior `M` aumenta o recall e o tamanho do índice.            |
| `efConstruction` | `64`  | Candidatos considerados ao construir o grafo; maior valor melhora a qualidade e demora mais. |
| `efSearch`       | `64`  | Candidatos considerados na consulta; maior valor aumenta o recall e o tempo.                 |

No benchmark isolado da busca vetorial, o HNSW levou **`0,318 ms`** (SBERT) e **`0,254 ms`** (Word2Vec), cerca de **19.308×** e **5.438×** mais rápido que a busca exata:

<div align="center">
  <img src="assets/corrida_busca.gif" alt="Corrida entre a busca exata e o HNSW na base completa" width="75%">
  <br>
  <sub>Tempos reais do benchmark na base completa (<code>efSearch = 64</code>, cache aquecido). O HNSW termina em menos de 1 ms, um tempo que nem aparece na escala de segundos.</sub>
</div>

### 4.3 Qualidade: o custo da aproximação

A coincidência mede quantos dos 5 artigos do HNSW também estão no Top-5 do cosseno exato:

| Representação       | `efSearch` | Busca (ms) | Coincidência | `Recall@5` |
| :------------------ | :--------: | ---------: | :----------: | ---------: |
| Word2Vec Average    |    `16`    |      0,123 |   4,1 / 5    |     82,0 % |
| Word2Vec Average    |    `64`    |      0,254 |   4,7 / 5    |     94,0 % |
| Word2Vec Average    |   `128`    |      0,417 |   5,0 / 5    |    100,0 % |
| Sentence Embeddings |    `16`    |      0,150 |   4,5 / 5    |     90,0 % |
| Sentence Embeddings |    `64`    |      0,318 |   5,0 / 5    |    100,0 % |
| Sentence Embeddings |   `128`    |      0,522 |   5,0 / 5    |    100,0 % |

Aumentar o `efSearch` melhora o recall e aumenta o tempo. Com o SBERT, `efSearch = 64` já atinge 100 %, e dobrar o valor só aumenta o tempo. Com o Word2Vec, foi preciso `128` para igualar o exato.

### 4.4 Quantização FP16 para caber na RAM (`IndexHNSWSQ`)

Em precisão padrão de 32 bits (FP32), o índice HNSW completo ultrapassaria `11 GiB` de RAM, forçando o sistema operacional a utilizar paginação em disco (_Swap_) e degradando a latência. Ao comprimir os vetores internos do grafo para **16 bits (`QT_fp16`)** com inserção em blocos de 50 mil vetores, o índice caiu para **`5,6 GiB`** (construído em `452,8 s`), cabendo integralmente nos 16 GB de RAM sem _Swap_.

```python
index = faiss.IndexHNSWSQ(dim, faiss.ScalarQuantizer.QT_fp16,
                          hnsw_m, faiss.METRIC_INNER_PRODUCT)
index.hnsw.efConstruction = ef_construction
# inserção em blocos de 50.000 vetores (build_hnsw_chunked)
```

### 4.5 Mapeamento em disco (`numpy.memmap`)

Para as medições de busca exata e leitura sob demanda, as matrizes brutas permanecem em arquivos binários mapeados em disco e são lidas em blocos, evitando alocar toda a matriz na memória principal.

| Arquivo              | Conteúdo                                 |   Tamanho |
| :------------------- | :--------------------------------------- | --------: |
| `w2v_vectors.mmap`   | Word2Vec Average (`float32`, dim 100)    | `2,5 GiB` |
| `sbert_vectors.mmap` | Sentence Embeddings (`float32`, dim 384) | `9,4 GiB` |
| `hnsw_w2v.index`     | Grafo HNSW do Word2Vec                   | `3,4 GiB` |
| `hnsw_sbert.index`   | Grafo HNSW do SBERT, quantizado em FP16  | `5,6 GiB` |

### 4.6 Escalabilidade

Ao aumentar os dados em **653×** (de 10.000 para 6.530.506 artigos), a busca exata cresce milhares de vezes, enquanto o HNSW cresce menos de dez vezes:

| Método                      | 10k (ms) | 10 GB (ms) | Crescimento |
| :-------------------------- | -------: | ---------: | ----------: |
| Word2Vec + Exato            |    0,094 |  1.379,747 |   14.716,6× |
| Word2Vec + HNSW             |    0,026 |      0,254 |        9,9× |
| Sentence Embeddings + Exato |    0,711 |  6.145,707 |    8.641,8× |
| Sentence Embeddings + HNSW  |    0,048 |      0,318 |        6,6× |

O crescimento do HNSW é muito inferior ao linear, compatível com um comportamento sublinear.

---

## 5. Recuperação do Texto Original no SQLite

Os arquivos de vetores e o índice HNSW armazenam apenas representações numéricas. Buscar os artigos retornados diretamente no `.jsonl` original de `10,2 GiB` exigiria varrer linhas de tamanho variável desde o início do arquivo em tempo linear $O(N)$ (vários segundos por consulta).

Para eliminar esse gargalo (`src/build_sqlite.py`), os documentos foram importados para um banco SQLite (`pubmed_10gb.db`) com um identificador sequencial `doc_id` (`0` a `6.530.505`) definido como `INTEGER PRIMARY KEY`, espelhando exatamente a posição do vetor no índice FAISS. No SQLite, a chave primária inteira é a chave da tabela _rowid_, organizada como uma **B-tree**: quando o HNSW devolve os `doc_id`s mais próximos, a consulta:

```sql
SELECT pmid, title, content FROM articles WHERE doc_id IN (...);
```

percorre poucos níveis da árvore e lê os blocos correspondentes no SSD em **`0,480 ms`** ($O(k \cdot \log N)$). O tempo observado também depende de cache e das páginas lidas.

> **Atenção:** a ordem dos registros no banco não pode ser alterada sem reconstruir os vetores e os índices, porque o `doc_id` retornado pelo HNSW deve apontar para o mesmo artigo. Veja a [regra de consistência](../src/README.md#4-regra-de-consistência-doc_id).

---

## 6. Cache no Servidor e Controle do Contexto na LLM Local

### 6.1 Persistência em memória na API

O servidor FastAPI (`src/api.py` e `src/rag_llm.py`) carrega o modelo SBERT e o índice HNSW apenas na primeira requisição e mantém as referências ativas em memória. Nas perguntas seguintes, não há custo de abertura de arquivo nem de inicialização de modelo. Por isso, a primeira pergunta é mais lenta que as demais.

### 6.2 Proteção preventiva de RAM (_guardrail_)

O `rag_llm.py` verifica a RAM livre em **duas etapas**, evitando travamentos em máquinas com pouca memória:

1. **Seleção automática da base:** se `PUBMED_DB` e `PUBMED_INDICES` não forem definidos, a base de 10 GB só é escolhida com pelo menos $7,5\text{ GiB}$ de RAM livre; caso contrário, o sistema usa a amostra de 10 mil artigos.
2. **Carga do grafo HNSW:** a carga é recusada se a RAM livre for menor que o tamanho do índice somado a uma margem de $1,2\text{ GiB}$ ($\approx 6,8\text{ GiB}$ para o índice de $5,6\text{ GiB}$), com uma mensagem orientando o uso da amostra de 10 mil artigos.

### 6.3 Janela enxuta no Ollama

A geração de texto pela LLM local (`phi3:mini`, 3,8B parâmetros) é a etapa mais custosa do sistema. Como o mecanismo de atenção do Transformer possui complexidade quadrática em relação ao tamanho do prompt ($O(n^2 \cdot d)$), limitamos o contexto aos **Top-3 artigos** truncados em **1.000 caracteres**, configuramos `num_ctx = 2048` e instruímos respostas objetivas de até 3 frases com citação obrigatória. Isso permite gerar respostas completas em **~3 a 4 segundos com GPU** (ou **~9,4 s** em média incluindo a tradução automática da pergunta).

---

## 7. Resumo Consolidado

|   #   | Estratégia Aplicada                                  | Gargalo Resolvido                                               | Impacto Obtido                                                                 |
| :---: | :--------------------------------------------------- | :-------------------------------------------------------------- | :----------------------------------------------------------------------------- |
| **1** | **Vetorização offline em GPU (FP16)**                | Processamento de 6,53M textos em CPU levaria dezenas de horas   | Aceleração de **~35×** na criação dos embeddings                               |
| **2** | **Normalização $L_2$ antecipada**                    | Cálculo repetido de normas e divisões na busca                  | Cosseno reduzido a produto interno simples ($u \cdot v$)                       |
| **3** | **Índice HNSW (`M=16`, `efSearch=64`)**              | Varredura linear $O(N \cdot d)$ (~2,5 bilhões de ops/consulta)  | Busca vetorial em **< 1 ms**, com **100% de Recall@5** nos Sentence Embeddings |
| **4** | **Quantização `QT_fp16` + `memmap`**                 | Índice FP32 ultrapassaria 11 GiB e causaria _Swap_              | Índice HNSW reduzido para **5,6 GiB** sem alocação total das matrizes          |
| **5** | **SQLite com `doc_id` como chave primária (B-tree)** | Leitura sequencial $O(N)$ no arquivo `.jsonl` de 10,2 GiB       | Recuperação de título, PMID e texto em **0,480 ms** ($O(\log N)$)              |
| **6** | **Cache na API + Prompt enxuto na LLM**              | Recarregamento de modelos e atenção quadrática $O(n^2 \cdot d)$ | Resposta completa com citações em **~3,5 a 9,4 s** localmente                  |

---

## 8. Observações sobre as Medições e Limitações

### Medições

- A busca exata depende de os dados estarem em cache do sistema operacional. O benchmark ([`results/README.md`](../results/README.md)) registra `6.145,7 ms` para a busca exata com SBERT, com cache aquecido; o relatório de otimização registrou `~342,8 ms` com a matriz de `9,4 GiB` em cache na RAM e `~10,6 s` em leitura direta do SSD via `memmap`. São rodadas distintas e não devem ser comparadas diretamente.
- O mesmo vale para o HNSW: `0,318 ms` no benchmark isolado e `0,944 ms` no servidor FastAPI completo, com concorrência de recursos.

### Limitações

- Os resultados valem para as **10 perguntas** avaliadas e para um **único computador**.
- A qualidade foi medida em relação ao **cosseno exato**, e não à relevância julgada por especialistas.
- O efeito isolado da quantização FP16 sobre o `Recall@5` e o efeito do parâmetro `M` não foram medidos.

---

## Referências

1. MALKOV, Yury A.; YASHUNIN, Dmitry A. Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. _IEEE TPAMI_, v. 42, n. 4, 2020. DOI: <https://doi.org/10.1109/TPAMI.2018.2889473>.
2. JOHNSON, Jeff; DOUZE, Matthijs; JÉGOU, Hervé. Billion-scale similarity search with GPUs. _IEEE Transactions on Big Data_, v. 7, n. 3, p. 535–547, 2021. <https://ieeexplore.ieee.org/document/8733051>.
3. REIMERS, Nils; GUREVYCH, Iryna. Sentence-BERT: sentence embeddings using Siamese BERT-networks. In: _EMNLP-IJCNLP 2019_. <https://aclanthology.org/D19-1410/>.
4. MIKOLOV, Tomas et al. Efficient estimation of word representations in vector space. _arXiv:1301.3781_, 2013. <https://arxiv.org/abs/1301.3781>.
5. ABDIN, Marah et al. Phi-3 technical report. _arXiv:2404.14219_, 2024. <https://arxiv.org/abs/2404.14219>.

---

<div align="center">

[Voltar ao README principal](../README.md) · [Scripts e Execução](../src/README.md) · [Resultados e Benchmarks](../results/README.md)

</div>
