<div align="center">

# Resultados e Benchmarks (`results/`)

**Comparativo de Desempenho, Escalabilidade e Recall@5 (10k vs. 10,2 GB)**

[Resumo dos Números](#1-resumo-dos-números-da-base-completa-653m-artigos) · [Comparação Visual](#2-comparação-visual-10-gb-vs-10000-artigos) · [Metodologia](#3-metodologia) · [Arquivos Gerados](#4-arquivos-gerados)

</div>

---

Saídas geradas pelo [`src/search_benchmark.py`](../src/README.md#3-executar-os-benchmarks-e-perguntas-avulsas). Cada subpasta corresponde a uma escala de base de dados avaliada:

| Pasta         | Base                              |         Artigos |
| :------------ | :-------------------------------- | --------------: |
| `sample_10k/` | Amostra leve                      |        `10.000` |
| `full_10gb/`  | Base completa do PubMed (10,2 GB) | **`6.530.506`** |

---

## 1. Resumo dos Números da Base Completa (6,53M Artigos)

| Método                               |       Complexidade       | Busca vetorial | Total por consulta¹ | Coincidência com o exato (`Recall@5`) |
| :----------------------------------- | :----------------------: | -------------: | ------------------: | ------------------------------------: |
| Word2Vec Average + Cosseno Exato     |      $O(N \cdot d)$      | `1.379,747 ms` |      `1.379,982 ms` |                `100 %` _(Referência)_ |
| Word2Vec Average + HNSW (`ef=64`)    | $\sim O(\log N \cdot d)$ | **`0,254 ms`** |      **`0,596 ms`** |                **`94 %`** _(4,7 / 5)_ |
| Sentence Embeddings + Cosseno Exato  |      $O(N \cdot d)$      | `6.145,707 ms` |      `6.156,452 ms` |                `100 %` _(Referência)_ |
| Sentence Embeddings + HNSW (`ef=64`) | $\sim O(\log N \cdot d)$ | **`0,318 ms`** |     **`11,141 ms`** |               **`100 %`** _(5,0 / 5)_ |

¹ _Vetorização da pergunta + busca vetorial + recuperação no SQLite._

> **Atenção ao comparar tempos:** A busca exata depende de onde a matriz está — em cache na RAM é muito mais rápida do que lida do SSD. O `search_benchmark.py` registra os tempos como medianas com o cache do sistema aquecido. Os tempos por etapa da documentação de otimização ([`docs/README.md`](../docs/README.md)) foram medidos em outra rodada e, por isso, podem diferir.

---

## 2. Comparação Visual: 10 GB vs. 10.000 Artigos

### Crescimento de Tempo por Escala (`10k` $\rightarrow$ `6,53M`)

Ao aumentar o volume de dados em **653×**, a busca linear exata cresce de `8.641×` (SBERT) a `14.717×` (Word2Vec), enquanto o índice **HNSW** cresce apenas de `6,6×` a `9,9×`:

<div align="center">
  <img src="full_10gb/grafico_5_escala_10k_vs_10gb.png" alt="Escala 10k vs 10GB" width="85%">
</div>

### Tempo de Busca dos 4 Métodos (`10 GB` vs. `10k`)

|                             Base Completa (`6.530.506` artigos)                             |                            Amostra Leve (`10.000` artigos)                             |
| :-----------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------: |
| <img src="full_10gb/grafico_1_tempo_busca_10gb.png" alt="Tempo de busca 10GB" width="100%"> | <img src="sample_10k/grafico_1_tempo_busca.png" alt="Tempo de busca 10k" width="100%"> |

### HNSW vs. Cosseno Exato (`10 GB` vs. `10k`)

|                             Base Completa (`6.530.506` artigos)                              |                             Amostra Leve (`10.000` artigos)                             |
| :------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------: |
| <img src="full_10gb/grafico_2_hnsw_vs_exato_10gb.png" alt="HNSW vs Exato 10GB" width="100%"> | <img src="sample_10k/grafico_2_hnsw_vs_exato.png" alt="HNSW vs Exato 10k" width="100%"> |

### Tempo por Fase da Consulta (`10 GB` vs. `10k`)

|                                Base Completa (`6.530.506` artigos)                                |                               Amostra Leve (`10.000` artigos)                                |
| :-----------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------: |
| <img src="full_10gb/grafico_3_fases_consulta_10gb.png" alt="Fases da consulta 10GB" width="100%"> | <img src="sample_10k/grafico_3_fases_consulta.png" alt="Fases da consulta 10k" width="100%"> |

### Efeito do `efSearch` no Tempo e no `Recall@5` (`10 GB` vs. `10k`)

|                                Base Completa (`6.530.506` artigos)                                |                               Amostra Leve (`10.000` artigos)                                |
| :-----------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------: |
| <img src="full_10gb/grafico_4_variacao_ef_10gb.png" alt="Variação de efSearch 10GB" width="100%"> | <img src="sample_10k/grafico_4_variacao_ef.png" alt="Variação de efSearch 10k" width="100%"> |

---

## 3. Metodologia

- **Perguntas:** 10 perguntas biomédicas padrão, em inglês.
- **Top-k:** 5 artigos por consulta.
- **Tempos:** Mediana de 5 repetições por pergunta; depois, média entre as perguntas. A busca exata na base completa é medida em 3 perguntas (varredura linear em blocos a partir do disco).
- **Qualidade:** A "coincidência" é quantos dos 5 artigos do HNSW também aparecem no Top-5 do cosseno exato (equivale ao `Recall@5`).
- **`efSearch` principal:** `64`. Os resultados versionados da base completa usam o conjunto padrão de `--efs` (`16`, `64` e `128`); os da amostra `10k` incluem também `32` e `256`.

---

## 4. Arquivos Gerados

| Em `sample_10k/`               | Em `full_10gb/`                     | Conteúdo                                                                                                 |
| :----------------------------- | :---------------------------------- | :------------------------------------------------------------------------------------------------------- |
| `relatorio.txt`                | `relatorio_10gb.txt`                | Relatório completo: tempos, speedup, coincidência com o exato, `efSearch`, escala e artigos encontrados. |
| `metricas.json`                | `metricas_10gb.json`                | Mesmos números em formato de máquina (`num_docs`, `top_k`, `tabela`, `resumo_por_ef`, `recall_medio`).   |
| `artigos_encontrados.json`     | `artigos_encontrados_10gb.json`     | Top-5 de cada método para cada pergunta (`PMID`, título, score).                                         |
| `grafico_1_tempo_busca.png`    | `grafico_1_tempo_busca_10gb.png`    | Tempo de busca dos 4 métodos.                                                                            |
| `grafico_2_hnsw_vs_exato.png`  | `grafico_2_hnsw_vs_exato_10gb.png`  | HNSW × cosseno exato.                                                                                    |
| `grafico_3_fases_consulta.png` | `grafico_3_fases_consulta_10gb.png` | Tempo de cada fase da consulta (vetorização, busca, SQLite).                                             |
| `grafico_4_variacao_ef.png`    | `grafico_4_variacao_ef_10gb.png`    | Efeito do `efSearch` no tempo e no `Recall@5`.                                                           |
| —                              | `grafico_5_escala_10k_vs_10gb.png`  | Crescimento do tempo de 10 mil para 6,5 milhões de artigos (gerado com `--ref-10k`).                     |

---

<div align="center">

[Voltar ao README principal](../README.md) · [Scripts e Execução](../src/README.md) · [Ver Otimizações](../docs/README.md)

</div>
