import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

from search_benchmark import busca_exata, busca_hnsw, buscar_artigos


# CONFIGURAÇÃO DAS BASES
# Os caminhos são calculados a partir da localização deste arquivo, não do
# diretório atual do terminal. Ajuste apenas as constantes abaixo se a sua
# estrutura de pastas for diferente.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Base completa (10 GB / 6.530.506 artigos).
DB_10GB = PROJECT_ROOT / "10gb dados" / "Arquivo em Sqlite" / "pubmed_10gb.db"
INDICES_10GB = PROJECT_ROOT / "10gb dados" / "Resultado_da_Vetorizacao"
NUM_DOCS_10GB = 6_530_506

# Amostra de teste (10k artigos).
DB_10K = PROJECT_ROOT / "data" / "pubmed_10k_sample.db"
INDICES_10K = PROJECT_ROOT / "indices" / "indice_pubmed_10k"
NUM_DOCS_10K = 10_000

BASES: dict[str, dict[str, Any]] = {
    "10k": {
        "rotulo": "BASE 10K (amostra de teste)",
        "db_path": DB_10K,
        "indices_dir": INDICES_10K,
        "num_docs": NUM_DOCS_10K,
    },
    "10gb": {
        "rotulo": "BASE 10 GB (base completa)",
        "db_path": DB_10GB,
        "indices_dir": INDICES_10GB,
        "num_docs": NUM_DOCS_10GB,
    },
}

# Seleção da base ativa. Ordem de prioridade:
#   1. argumento `base=` nas funções (ou --base na linha de comando);
#   2. função selecionar_base();
#   3. variável de ambiente RAG_BASE ("10k" ou "10gb");
#   4. padrão abaixo.
BASE_PADRAO = "10gb"
_base_ativa: str | None = None


"""
Exemplo para o membro 5:
from src.rag_llm import responder_pergunta, selecionar_base

selecionar_base("10k")   # ou "10gb"
texto_resposta = responder_pergunta("Qual o tratamento de primeira linha para diabetes tipo 2?")

# Também é possível escolher a base por chamada:
texto_resposta = responder_pergunta("...", base="10k")
"""

SYSTEM_PROMPT = """Você é um assistente médico rigoroso.
REGRAS OBRIGATÓRIAS:
1. Responda SEMPRE em português do Brasil, mesmo que as sinopses estejam em inglês.
2. Use APENAS as informações das sinopses fornecidas. Não invente dados nem nomes de autores.
3. Não invente resultados, números, doses, recomendações ou conclusões.
4. Cite os artigos EXCLUSIVAMENTE usando [1], [2], [3] no final das frases. Nunca escreva "PMID" ou nomes de autores no texto.
5. Não invente referências. Use somente os números disponíveis.
6. Se os artigos não trouxerem informação suficiente para responder, diga isso
   claramente e não tente completar a resposta com conhecimento externo.
7. Seja direto e conciso (máximo de 3 frases), mas não corte uma frase no meio.
8. Não inclua uma lista bibliográfica própria; as fontes serão exibidas pelo sistema.
9. Não repita ideias, não faça parágrafos de resumo ao final e não escreva cabeçalhos como "### Resposta:".
10. Use apenas os artigos que tratam diretamente da pergunta.
11. Nunca escreva valores de p, intervalos de confiança, porcentagens ou qualquer número
    que não esteja literalmente nas sinopses. Em respostas de definição, não use números.
"""

PROMPT_TRADUCAO = """Traduza a pergunta abaixo para inglês, preservando exatamente seu significado.
Retorne somente a pergunta traduzida, sem explicações, aspas ou comentários.
Não responda à pergunta.

Pergunta:
{pergunta}
"""

STOP = ["PERGUNTA:", "RESPOSTA:", "SINOPSES:", "\n\nEm resumo", "\n\nPortanto", "### Resposta"]
TENTATIVAS_OLLAMA = [
    {
        "temperature": 0.0,
        "seed": 0,
        "repeat_penalty": 1.12,
        "repeat_last_n": 128,
        "num_predict": 480,
        "num_ctx": 4096,
        "stop": STOP,
    },
    {
        "temperature": 0.2,
        "repeat_penalty": 1.18,
        "repeat_last_n": 128,
        "num_predict": 480,
        "num_ctx": 4096,
        "stop": STOP,
    },
]
MAX_CHARS_SINOPSE = 1000

# Cache em memória para não recarregar SBERT e FAISS a cada pergunta do front-end.
# A chave inclui o nome da base, então 10k e 10gb nunca se misturam.
_CACHE_BUSCA: dict[tuple[str, str, str], dict[str, Any]] = {}


class ErroRAG(Exception):
    pass


class ErroBase(ErroRAG):
    pass


class ErroLLM(ErroRAG):
    pass


def _campo(obj: Any, chave: str, padrao=None):
    if isinstance(obj, dict):
        return obj.get(chave, padrao)
    return getattr(obj, chave, padrao)


# ---------------------------------------------------------------------------
# SELEÇÃO DA BASE
# ---------------------------------------------------------------------------
def _normalizar_nome_base(nome: str) -> str:
    chave = str(nome or "").strip().lower().replace(" ", "")
    if chave in {"10gb", "10g", "completa", "full"}:
        return "10gb"
    if chave in {"10k", "amostra", "teste", "sample"}:
        return "10k"
    raise ErroBase(
        f"Base inválida: '{nome}'. Use uma destas opções: "
        + ", ".join(f"'{b}'" for b in BASES)
        + "."
    )


def selecionar_base(nome: str) -> str:
    """Define a base ativa ('10k' ou '10gb') para as próximas consultas."""
    global _base_ativa
    _base_ativa = _normalizar_nome_base(nome)
    print(f"[RAG] Base selecionada: {BASES[_base_ativa]['rotulo']}")
    return _base_ativa


def obter_base_ativa() -> str:
    """Retorna o nome da base ativa, resolvendo a prioridade de configuração."""
    if _base_ativa is not None:
        return _base_ativa
    return _normalizar_nome_base(os.environ.get("RAG_BASE") or BASE_PADRAO)


def _resolver_base(
    base: str | None = None,
    db_path: str | None = None,
    indices_dir: str | None = None,
) -> dict[str, Any]:
    """Monta a configuração final (nome, caminhos e total esperado de documentos)."""
    nome = _normalizar_nome_base(base) if base else obter_base_ativa()
    cfg = BASES[nome]
    return {
        "nome": nome,
        "rotulo": cfg["rotulo"],
        "db_path": str(db_path) if db_path else str(cfg["db_path"]),
        "indices_dir": str(indices_dir) if indices_dir else str(cfg["indices_dir"]),
        "num_docs": cfg["num_docs"],
    }


def _carregar_motor_sbert(config: dict[str, Any]):
    """Carrega SQLite, SBERT, vetores memmap e índice HNSW apenas uma vez por base."""
    nome_base = config["nome"]
    rotulo = config["rotulo"]
    db_path = config["db_path"]
    indices_dir = config["indices_dir"]
    esperado = config["num_docs"]

    chave = (nome_base, str(db_path), str(indices_dir))
    if chave in _CACHE_BUSCA:
        return _CACHE_BUSCA[chave]

    print(f"\n[RAG] Carregando {rotulo}...")

    pasta = Path(indices_dir)
    metadata_path = pasta / "metadata.json"
    vetores_path = pasta / "sbert_vectors.mmap"
    indice_path = pasta / "hnsw_sbert.index"

    arquivos_ausentes = [
        str(p) for p in (metadata_path, vetores_path, indice_path) if not p.is_file()
    ]
    if arquivos_ausentes:
        raise ErroBase(
            f"[{rotulo}] Arquivos do índice não encontrados: "
            + ", ".join(arquivos_ausentes)
        )
    if not Path(db_path).is_file():
        raise ErroBase(f"[{rotulo}] Banco SQLite não encontrado: {db_path}")

    try:
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        n_docs = int(meta["num_docs"])
        dim_sbert = int(meta["sbert_dim"])
        nome_modelo = meta.get(
            "sbert_model", "sentence-transformers/all-MiniLM-L6-v2"
        )

        with sqlite3.connect(str(db_path)) as conn:
            total_banco = conn.execute(
                "SELECT COUNT(*) FROM articles"
            ).fetchone()[0]

        # Validação 1: banco e índices precisam ter sido gerados juntos.
        if total_banco != n_docs:
            raise ErroBase(
                f"[{rotulo}] Banco e índices incompatíveis: o SQLite tem "
                f"{total_banco:,} artigos, mas o metadata.json dos índices informa "
                f"{n_docs:,}. Use o banco e a pasta de índices gerados juntos."
            )

        # Validação 2: a quantidade precisa bater com a base selecionada.
        # Isso impede, por exemplo, abrir índices de 10k com a base '10gb' ativa.
        if n_docs != esperado:
            raise ErroBase(
                f"[{rotulo}] A pasta de índices contém {n_docs:,} documentos; era "
                f"esperado {esperado:,}. Verifique se a base selecionada "
                f"('{nome_base}') corresponde aos caminhos configurados."
            )

        if not Path(nome_modelo).exists() and "all-MiniLM-L6-v2" in nome_modelo:
            nome_modelo = "sentence-transformers/all-MiniLM-L6-v2"

        sbert = SentenceTransformer(nome_modelo, device="cpu")
        vetores = np.memmap(
            vetores_path,
            dtype=np.float32,
            mode="r",
            shape=(n_docs, dim_sbert),
        )
        indice_hnsw = faiss.read_index(
            str(indice_path), faiss.IO_FLAG_MMAP
        )

        # Validação 3: o índice HNSW também precisa ter a quantidade esperada.
        if indice_hnsw.ntotal != n_docs:
            raise ErroBase(
                f"[{rotulo}] Índice HNSW incompatível: contém "
                f"{indice_hnsw.ntotal:,} vetores, mas o metadata.json informa "
                f"{n_docs:,}."
            )

        indice_hnsw.hnsw.efSearch = 64

        linha = "=" * 52
        print(f"\n{linha}")
        print(f"  RAG - BASE ATIVA: {rotulo}")
        print(linha)
        print(f"  Banco SQLite:        {Path(db_path).resolve()}")
        print(f"  Artigos no SQLite:   {total_banco:,}")
        print(f"  Pasta de índices:    {pasta.resolve()}")
        print(f"  Artigos no metadata: {n_docs:,}")
        print(f"  Vetores no HNSW:     {indice_hnsw.ntotal:,}")
        print(f"  Esperado para '{nome_base}': {esperado:,}")
        print(f"  CONFIRMADO: base '{nome_base}' carregada com sucesso.")
        print(f"{linha}\n")

        motor = {
            "nome_base": nome_base,
            "rotulo": rotulo,
            "db_path": str(db_path),
            "sbert": sbert,
            "vetores": vetores,
            "indice_hnsw": indice_hnsw,
        }
        _CACHE_BUSCA[chave] = motor
        return motor
    except ErroRAG:
        raise
    except Exception as erro:
        raise ErroBase(
            f"[{rotulo}] Não foi possível carregar a base/índices: {erro}"
        ) from erro


def buscar_artigos_reais(
    pergunta: str,
    metodo_busca: str = "hnsw",
    top_k: int = 3,
    db_path: str | None = None,
    indices_dir: str | None = None,
    base: str | None = None,
) -> tuple[list[dict], float]:
    """
    Executa a busca semântica real (SBERT + HNSW ou Cosseno Exato) nos arquivos
    da base selecionada e retorna (lista_de_artigos, tempo_ms).

    Se `base` for None, usa a base ativa (selecionar_base / RAG_BASE / padrão).
    `db_path` e `indices_dir` são opcionais e sobrescrevem os caminhos da base.
    """
    inicio = time.perf_counter()
    config = _resolver_base(base, db_path, indices_dir)
    motor = _carregar_motor_sbert(config)

    try:
        vetor = motor["sbert"].encode(
            [pergunta],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        consulta = np.asarray(vetor, dtype=np.float32)

        if metodo_busca.lower() == "exato":
            ids, scores = busca_exata(consulta, motor["vetores"], top_k)
        elif metodo_busca.lower() == "hnsw":
            ids, scores = busca_hnsw(consulta, motor["indice_hnsw"], top_k)
        else:
            raise ErroBase(
                f"Método de busca inválido: {metodo_busca}. Use 'hnsw' ou 'exato'."
            )

        with sqlite3.connect(motor["db_path"]) as conn:
            artigos = buscar_artigos(conn, ids, scores)

        return artigos or [], round((time.perf_counter() - inicio) * 1000, 2)
    except ErroRAG:
        raise
    except Exception as erro:
        raise ErroBase(f"Falha durante a busca dos artigos: {erro}") from erro


_PT = {"o", "que", "qual", "quais", "como", "para", "sobre", "com", "em",
       "uma", "não", "é", "são", "tratamento", "doença"}


def _parece_portugues(pergunta: str) -> bool:
    texto = pergunta.lower()
    return bool(set(re.findall(r"\w+", texto)) & _PT) or bool(re.search(r"[ãõç]", texto))


def traduzir_pergunta_busca(
    pergunta: str, modelo: str = "phi3:mini"
) -> tuple[str, bool]:
    if not _parece_portugues(pergunta):
        return pergunta, False

    try:
        resposta = ollama.chat(
            model=modelo,
            messages=[
                {
                    "role": "user",
                    "content": PROMPT_TRADUCAO.format(pergunta=pergunta),
                }
            ],
            options={
                "temperature": 0.0,
                "num_predict": 100,
                "num_ctx": 2048,
            },
        )
        texto = _campo(_campo(resposta, "message", {}), "content", "")
        texto = str(texto or "").strip().strip('"').strip("'")
        if texto and len(texto) >= 4:
            return texto, texto.casefold() != pergunta.casefold()
    except Exception:
        pass

    return pergunta, False


def _montar_contexto(artigos: list[dict]) -> str:
    blocos = []
    for i, art in enumerate(artigos, start=1):
        titulo = art.get("titulo") or "Título não informado"
        sinopse = art.get("sinopse") or art.get("trecho") or ""
        blocos.append(
            f"[{i}]\nTítulo: {titulo}\n"
            f"Trecho: {str(sinopse)[:MAX_CHARS_SINOPSE]}"
        )
    return "\n\n".join(blocos)


def _limpar_repeticoes(texto: str) -> tuple[str, bool]:
    texto_sem_bloco = re.split(
        r"(?:\n+|\s+)#{1,6}\s*resposta\s*:?",
        texto.strip(),
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()

    linhas = [p.strip() for p in re.split(r"\n+", texto_sem_bloco) if p.strip()]
    unicas = []
    vistas = set()
    for linha in linhas:
        chave = re.sub(r"\W+", "", linha.casefold())
        if chave and chave not in vistas:
            vistas.add(chave)
            unicas.append(linha)

    resultado = "\n\n".join(unicas).strip()
    truncada = False
    if resultado and resultado[-1] not in ".!?":
        ultimo_ponto = max(
            resultado.rfind("."), resultado.rfind("!"), resultado.rfind("?")
        )
        if ultimo_ponto > 40:
            resultado = resultado[: ultimo_ponto + 1].strip()
        else:
            truncada = True
    return resultado, truncada


def gerar_resposta(
    pergunta: str, artigos: list[dict], modelo: str = "phi3:mini"
) -> dict:
    """Envia a pergunta + sinopses recuperadas para a LLM local no Ollama."""
    if not artigos:
        return {
            "resposta": (
                "Não encontrei artigos na base para esta pergunta. "
                "Tente reformular a busca."
            ),
            "tempo_segundos": 0.0,
            "modelo": modelo,
            "resposta_truncada": False,
        }

    contexto = _montar_contexto(artigos)
    user_prompt = (
        f"ARTIGOS RECUPERADOS:\n{contexto}\n\n"
        f"PERGUNTA: {pergunta}\n\n"
        "Responda em português em até 3 frases curtas e cite os artigos usando [1], [2] etc."
    )

    inicio = time.perf_counter()
    ultimo_erro = None

    for opcoes in TENTATIVAS_OLLAMA:
        try:
            resposta = ollama.chat(
                model=modelo,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                options=opcoes,
            )
            mensagem = _campo(resposta, "message", {})
            texto = _campo(mensagem, "content", "")
            if not texto or not str(texto).strip():
                raise ErroLLM("O Ollama retornou uma resposta vazia.")
            texto_limpo, truncada = _limpar_repeticoes(str(texto))
            return {
                "resposta": texto_limpo or str(texto).strip(),
                "tempo_segundos": round(time.perf_counter() - inicio, 2),
                "modelo": modelo,
                "resposta_truncada": truncada,
            }
        except Exception as erro:
            if isinstance(erro, ErroLLM):
                raise
            if "repeat limit" not in str(erro).lower():
                raise ErroLLM(
                    f"Erro ao gerar resposta com o Ollama ({modelo}): {erro}"
                ) from erro
            ultimo_erro = erro

    return {
        "resposta": (
            "Não foi possível concluir a resposta porque o modelo entrou em "
            "repetição durante a geração. Tente novamente ou selecione outro modelo."
        ),
        "tempo_segundos": round(time.perf_counter() - inicio, 2),
        "modelo": modelo,
        "resposta_truncada": True,
    }


def _normalizar_fontes(artigos: list[dict], resposta: str) -> list[dict]:
    citacoes = {int(n) for n in re.findall(r"\[(\d+)\]", resposta or "")}
    fontes = []

    for rank, art in enumerate(artigos, start=1):
        pmid = str(art.get("pmid", "")).strip()
        titulo = str(art.get("titulo") or f"PMID {pmid or 'não informado'}")
        trecho = str(art.get("sinopse") or art.get("trecho") or "")
        score = art.get("score", art.get("similaridade"))

        try:
            score = float(score) if score is not None else None
        except (TypeError, ValueError):
            score = None

        fontes.append(
            {
                "rank": rank,
                "ref": rank,
                "pmid": pmid,
                "titulo": titulo,
                "trecho": trecho[:MAX_CHARS_SINOPSE],
                "score": score,
                "url": (
                    f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid.isdigit() else ""
                ),
                "citada": rank in citacoes,
            }
        )
    return fontes


def _validar_citacoes(resposta: str, quantidade_fontes: int):
    encontradas = re.findall(r"\[(\d+)\]", resposta or "")
    invalidas = sorted(
        {f"[{n}]" for n in encontradas if int(n) < 1 or int(n) > quantidade_fontes}
    )
    texto = re.sub(
        r"\[(\d+)\]",
        lambda m: "" if int(m.group(1)) < 1 or int(m.group(1)) > quantidade_fontes
        else m.group(0),
        resposta or "",
    )
    texto = re.sub(r" {2,}", " ", texto)
    texto = re.sub(r"\s+([,.;:])", r"\1", texto).strip()
    return texto, invalidas


def _contexto_normalizado(artigos: list[dict]) -> str:
    contexto = " ".join(
        str(art.get("sinopse") or art.get("trecho") or "") for art in artigos
    )
    return contexto.replace(",", ".").replace(" ", "")


# Valores-p como "(p>0.05)", "(P < 0,01)" ou "p=0.03" soltos no texto.
_REGEX_P_PARENTESES = re.compile(
    r"\s*\(\s*[pP]\s*(?:<=|>=|[<>=\u2264\u2265])\s*(\d*[.,]?\d+)\s*\)"
)
_REGEX_P_SOLTO = re.compile(
    r"\s*\b[pP]\s*(?:<=|>=|[<>=\u2264\u2265])\s*(\d*[.,]?\d+)"
)


def _remover_estatisticas_nao_suportadas(
    resposta: str, artigos: list[dict]
) -> tuple[str, list[str]]:
    """Remove valores-p que não aparecem nas sinopses (invenção típica do modelo)."""
    contexto = _contexto_normalizado(artigos)
    removidos: list[str] = []

    def _substituir(m: re.Match) -> str:
        valor = m.group(1).replace(",", ".")
        if valor in contexto:
            return m.group(0)
        removidos.append(m.group(0).strip())
        return ""

    texto = _REGEX_P_PARENTESES.sub(_substituir, resposta or "")
    texto = _REGEX_P_SOLTO.sub(_substituir, texto)
    texto = re.sub(r" {2,}", " ", texto)
    texto = re.sub(r"\s+([,.;:])", r"\1", texto).strip()
    return texto, removidos


# Casa citações como [1], [12], [1, 2] ou [1;2].
_REGEX_CITACAO = re.compile(r"\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]")


def _numeros_nao_suportados(resposta: str, artigos: list[dict]) -> list[str]:
    # Remove PMIDs escritos no texto e também os marcadores de citação [1], [2]...
    # Os números das citações são referências às fontes, não dados clínicos, e
    # por isso não devem ser tratados como "números não suportados".
    resposta_sem_pmids = re.sub(
        r"\bPMID\s*:?\s*\d+\b",
        "",
        resposta or "",
        flags=re.IGNORECASE,
    )
    resposta_limpa = _REGEX_CITACAO.sub("", resposta_sem_pmids)

    pmids = {
        str(art.get("pmid", "")).strip()
        for art in artigos
        if art.get("pmid") is not None
    }

    contexto = " ".join(
        str(art.get("sinopse") or art.get("trecho") or "")
        for art in artigos
    )
    contexto_normalizado = contexto.replace(",", ".").replace(" ", "")

    numeros = set(
        re.findall(r"\b\d+(?:[.,]\d+)?\s*%?", resposta_limpa)
    )

    nao_suportados = []
    for numero in sorted(numeros):
        forma_normalizada = numero.replace(",", ".").replace(" ", "")

        if forma_normalizada.rstrip("%") in pmids:
            continue

        if forma_normalizada not in contexto_normalizado:
            nao_suportados.append(numero)

    return nao_suportados


def responder_pergunta_estruturado(
    pergunta: str,
    metodo_busca: str = "hnsw",
    modelo: str = "phi3:mini",
    top_k: int = 3,
    db_path: str | None = None,
    indices_dir: str | None = None,
    base: str | None = None,
) -> dict:
    pergunta = (pergunta or "").strip()
    if not pergunta:
        raise ErroRAG("Por favor, digite uma pergunta válida.")

    if metodo_busca.lower() not in {"hnsw", "exato"}:
        raise ErroRAG("Método de busca inválido. Use 'hnsw' ou 'exato'.")
    top_k = max(1, min(int(top_k), 10))

    # Resolve a base logo no início para falhar cedo se o nome for inválido.
    config = _resolver_base(base, db_path, indices_dir)
    print(
        f"[RAG] Base ativa: {config['rotulo']} | busca: SBERT + {metodo_busca.lower()}"
    )

    pergunta_busca, traduzida = traduzir_pergunta_busca(pergunta, modelo)

    # Não usa respostas simuladas: se a base/índices não existirem ou não
    # baterem com a quantidade esperada, interrompe com erro para não
    # apresentar resultados da base errada.
    artigos, tempo_busca_ms = buscar_artigos_reais(
        pergunta=pergunta_busca,
        metodo_busca=metodo_busca,
        top_k=top_k,
        db_path=config["db_path"],
        indices_dir=config["indices_dir"],
        base=config["nome"],
    )

    if not artigos:
        resposta = (
            "Não encontrei artigos na base que possam ser usados para responder "
            "à pergunta. Tente reformular a pergunta."
        )
        return {
            "resposta": resposta,
            "fontes": [],
            "base": config["nome"],
            "metodo_busca": metodo_busca,
            "modelo": modelo,
            "tempo_busca_ms": tempo_busca_ms,
            "tempo_llm_s": 0.0,
            "pergunta_busca": pergunta_busca,
            "traduzida": traduzida,
            "resposta_inconclusiva": True,
            "citacoes_invalidas": [],
            "numeros_nao_suportados": [],
            "estatisticas_removidas": [],
            "sem_citacao": True,
            "resposta_truncada": False,
            "sem_resultados": True,
            "modo_teste": False,
        }

    resultado = gerar_resposta(
        pergunta=pergunta,
        artigos=artigos,
        modelo=modelo,
    )

    texto_bruto = resultado["resposta"]
    for rank, art in enumerate(artigos, start=1):
        pmid = str(art.get("pmid", "")).strip()
        titulo = str(art.get("titulo") or "").strip()
        if pmid:
            texto_bruto = re.sub(
                rf"\(?PMID\s*:?\s*{re.escape(pmid)}\)?",
                f"[{rank}]",
                texto_bruto,
                flags=re.IGNORECASE,
            )
        if titulo:
            prefixo = re.escape(titulo[:35])
            texto_bruto = re.sub(
                rf"\((?:Trecho:\s*)?(?:T[íi]tulo:\s*)?{prefixo}[^)]*\)",
                f"[{rank}]",
                texto_bruto,
                flags=re.IGNORECASE,
            )

    resposta, citacoes_invalidas = _validar_citacoes(
        texto_bruto, len(artigos)
    )
    resposta, estatisticas_removidas = _remover_estatisticas_nao_suportadas(
        resposta, artigos
    )
    fontes = _normalizar_fontes(artigos, resposta)

    sem_citacao = not bool(re.search(r"\[(\d+)\]", resposta))
    texto_baixa_evidencia = (
        "não é possível concluir",
        "nao e possivel concluir",
        "não há informação suficiente",
        "nao ha informacao suficiente",
        "não encontrei informação suficiente",
        "não permite responder",
        "não permitem responder",
    )
    resposta_inconclusiva = (
        resultado["resposta_truncada"]
        or not resposta
        or any(frase in resposta.casefold() for frase in texto_baixa_evidencia)
    )

    return {
        "resposta": resposta,
        "fontes": fontes,
        "base": config["nome"],
        "metodo_busca": metodo_busca,
        "modelo": resultado["modelo"],
        "tempo_busca_ms": tempo_busca_ms,
        "tempo_llm_s": resultado["tempo_segundos"],
        "pergunta_busca": pergunta_busca,
        "traduzida": traduzida,
        "resposta_inconclusiva": resposta_inconclusiva,
        "citacoes_invalidas": citacoes_invalidas,
        "numeros_nao_suportados": _numeros_nao_suportados(resposta, artigos),
        "estatisticas_removidas": estatisticas_removidas,
        "sem_citacao": sem_citacao,
        "resposta_truncada": resultado["resposta_truncada"],
        "sem_resultados": False,
        "modo_teste": False,
    }


def responder_pergunta(
    pergunta: str,
    metodo_busca: str = "hnsw",
    modelo: str = "phi3:mini",
    top_k: int = 3,
    db_path: str | None = None,
    indices_dir: str | None = None,
    base: str | None = None,
) -> str:
    """
    FUNÇÃO PRINCIPAL PARA O FRONT-END / API (Membro 5).
    Recebe apenas o texto da pergunta (demais parâmetros são opcionais)
    e retorna uma string pronta com resposta, links PubMed e tempos.
    Use `base="10k"` ou `base="10gb"` (ou selecionar_base) para escolher a base.
    """
    try:
        dados = responder_pergunta_estruturado(
            pergunta=pergunta,
            metodo_busca=metodo_busca,
            modelo=modelo,
            top_k=top_k,
            db_path=db_path,
            indices_dir=indices_dir,
            base=base,
        )
    except ErroRAG as erro:
        return f"Erro no RAG: {erro}"

    fontes_md = "\n".join(
        f"- PMID {f['pmid']}: {f['titulo']} ({f['url']})"
        for f in dados["fontes"]
        if f.get("pmid")
    )
    aviso_mock = "\n[MODO TESTE]" if dados["modo_teste"] else ""
    return (
        f"{dados['resposta']}\n\n"
        f"Fontes consultadas:\n{fontes_md or 'Nenhuma fonte encontrada.'}\n\n"
        f"---\n"
        f"Base: {BASES[dados['base']]['rotulo']}\n"
        f"Busca: SBERT + {dados['metodo_busca']}{aviso_mock} "
        f"({dados['tempo_busca_ms']} ms) | "
        f"LLM: {dados['modelo']} ({dados['tempo_llm_s']} s)"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Teste do pipeline RAG.")
    parser.add_argument(
        "--base",
        choices=list(BASES),
        default=None,
        help="Base a usar: '10k' ou '10gb' (padrão: RAG_BASE ou "
        f"'{BASE_PADRAO}').",
    )
    parser.add_argument("--metodo", choices=["hnsw", "exato"], default="hnsw")
    parser.add_argument("--modelo", default="phi3:mini")
    parser.add_argument(
        "--pergunta",
        default=(
            "What are the first-line pharmacological treatments for "
            "type 2 diabetes mellitus?"
        ),
    )
    args = parser.parse_args()

    if args.base:
        selecionar_base(args.base)

    print(f"Base ativa: {BASES[obter_base_ativa()]['rotulo']}")
    print("Testando pipeline RAG completo...\n")
    print(
        responder_pergunta(
            args.pergunta, metodo_busca=args.metodo, modelo=args.modelo
        )
    )