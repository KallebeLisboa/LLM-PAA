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


"""
Exemplo para o membro 5:
from src.rag_llm import responder_pergunta

texto_resposta = responder_pergunta("Qual o tratamento de primeira linha para diabetes tipo 2?")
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
        "num_predict": 260,
        "num_ctx": 2048,
        "stop": STOP,
    },
    {
        "temperature": 0.2,
        "repeat_penalty": 1.18,
        "repeat_last_n": 128,
        "num_predict": 260,
        "num_ctx": 2048,
        "stop": STOP,
    },
]
MAX_CHARS_SINOPSE = 1000

# Cache em memória para não recarregar SBERT e FAISS a cada pergunta do front-end
_CACHE_BUSCA: dict[tuple[str, str], dict[str, Any]] = {}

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


def _ram_disponivel_gib() -> float:
    """Retorna a RAM disponível aproximada em GiB para evitar OOM em notebooks de 8 GB."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for linha in f:
                if linha.startswith("MemAvailable:"):
                    kb = int(linha.split()[1])
                    return kb / (1024 ** 2)
    except OSError:
        pass
    try:
        import psutil
        return psutil.virtual_memory().available / (1024 ** 3)
    except Exception:
        return 8.0


def _resolver_base_padrao(db_path: str | None, indices_dir: str | None) -> tuple[str, str]:
    """
    Seleciona automaticamente a melhor base disponível conforme a RAM da máquina:
    - Respeita PUBMED_DB / PUBMED_INDICES se definidos no ambiente;
    - Usa 10 GB se disponível E houver RAM livre suficiente (>= 7.5 GiB, ex: Desktop 16 GB);
    - Caso contrário (ex: Notebook 8 GB rodando junto com Ollama), prioriza a amostra real 10k
      para evitar travamento por falta de memória (OOM), caindo para 10 GB em busca sob demanda se 10k não existir.
    """
    env_db = os.environ.get("PUBMED_DB")
    env_idx = os.environ.get("PUBMED_INDICES")
    if env_db and env_idx:
        return env_db, env_idx

    if db_path and indices_dir:
        return db_path, indices_dir

    tem_10gb = Path("data/pubmed_10gb.db").is_file() and (Path("indices/indice_pubmed_10gb/metadata.json")).is_file()
    tem_10k = Path("data/pubmed_10k_sample.db").is_file() and (Path("indices/indice_pubmed_10k/metadata.json")).is_file()

    if tem_10gb and _ram_disponivel_gib() >= 7.5:
        return "data/pubmed_10gb.db", "indices/indice_pubmed_10gb"
    if tem_10k:
        return "data/pubmed_10k_sample.db", "indices/indice_pubmed_10k"
    if tem_10gb:
        return "data/pubmed_10gb.db", "indices/indice_pubmed_10gb"
    return "data/pubmed_10k_sample.db", "indices/indice_pubmed_10k"


def _carregar_motor_sbert(db_path: str, indices_dir: str, carregar_hnsw: bool = True):
    """Carrega SQLite, SBERT e vetores memmap; só carrega HNSW na RAM quando necessário e seguro."""
    chave = (str(db_path), str(indices_dir))
    motor = _CACHE_BUSCA.get(chave)

    pasta = Path(indices_dir)
    metadata_path = pasta / "metadata.json"
    vetores_path = pasta / "sbert_vectors.mmap"
    indice_path = pasta / "hnsw_sbert.index"

    if motor is None:
        arquivos_ausentes = [
            str(p) for p in (metadata_path, vetores_path) if not p.is_file()
        ]
        if carregar_hnsw and not indice_path.is_file():
            arquivos_ausentes.append(str(indice_path))
        if arquivos_ausentes:
            raise ErroBase(
                "Arquivos do índice não encontrados: " + ", ".join(arquivos_ausentes)
            )
        if not Path(db_path).is_file():
            raise ErroBase(f"Banco SQLite não encontrado: {db_path}")

        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            n_docs = int(meta["num_docs"])
            dim_sbert = int(meta["sbert_dim"])
            nome_modelo = meta.get(
                "sbert_model", "sentence-transformers/all-MiniLM-L6-v2"
            )

            modelo_local = Path("models/all-MiniLM-L6-v2")
            if modelo_local.is_dir():
                nome_modelo = str(modelo_local)
            elif not Path(nome_modelo).exists() and "all-MiniLM-L6-v2" in nome_modelo:
                nome_modelo = "sentence-transformers/all-MiniLM-L6-v2"

            sbert = SentenceTransformer(nome_modelo, device="cpu")
            vetores = np.memmap(
                vetores_path,
                dtype=np.float32,
                mode="r",
                shape=(n_docs, dim_sbert),
            )

            motor = {
                "db_path": str(db_path),
                "sbert": sbert,
                "vetores": vetores,
                "indice_hnsw": None,
                "indice_path": indice_path,
                "n_docs": n_docs,
            }
            _CACHE_BUSCA[chave] = motor
        except ErroRAG:
            raise
        except Exception as erro:
            raise ErroBase(f"Não foi possível carregar a base/índices: {erro}") from erro

    if carregar_hnsw and motor["indice_hnsw"] is None:
        if not indice_path.is_file():
            raise ErroBase(f"Índice HNSW não encontrado: {indice_path}")
        indice_gib = indice_path.stat().st_size / (1024 ** 3)
        ram_livre = _ram_disponivel_gib()
        # Evita que o FAISS aloque 5,6 GiB de HNSW em máquinas sem RAM suficiente (ex: notebook 8 GB)
        if indice_gib > 2.0 and ram_livre < (indice_gib + 1.2):
            raise ErroBase(
                f"RAM insuficiente ({ram_livre:.1f} GiB livres) para carregar o grafo HNSW de 10 GB "
                f"({indice_gib:.1f} GiB) junto com o Ollama. Use a amostra 10k no notebook ou rode os 10 GB no Desktop de 16 GB."
            )
        indice_hnsw = faiss.read_index(str(indice_path), faiss.IO_FLAG_MMAP)
        indice_hnsw.hnsw.efSearch = 64
        motor["indice_hnsw"] = indice_hnsw

    return motor


def buscar_artigos_reais(
    pergunta: str,
    metodo_busca: str = "hnsw",
    top_k: int = 3,
    db_path: str | None = None,
    indices_dir: str | None = None,
) -> tuple[list[dict], float]:
    """
    Executa a busca semântica real (SBERT + HNSW ou Cosseno Exato) nos arquivos
    do projeto e retorna (lista_de_artigos, tempo_ms).
    """
    db_path, indices_dir = _resolver_base_padrao(db_path, indices_dir)
    usar_hnsw = metodo_busca.lower() == "hnsw"
    motor = _carregar_motor_sbert(db_path, indices_dir, carregar_hnsw=usar_hnsw)
    inicio = time.perf_counter()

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
        elif usar_hnsw:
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


def _parece_portugues(pergunta: str) -> bool:
    texto = f" {pergunta.lower()} "
    marcadores = (
        " qual ", " quais ", " como ", " para ", " sobre ", " tratamento ",
        " doença ", " doenças ", " diabetes ", " evidência ", " evidencias ",
        " primeira ", " são ", " está ", " dos ", " das ", " com ", " em ",
        " que ", " não ", " uma ", " o ", " a ",
    )
    return any(m in texto for m in marcadores) or bool(
        re.search(r"[ãõáéíóúâêôç]", pergunta.lower())
    )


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


def _numeros_nao_suportados(resposta: str, artigos: list[dict], pergunta: str = "") -> list[str]:
    texto_limpo = re.sub(r"\[\s*\d+\s*\]", " ", resposta or "")
    texto_limpo = re.sub(
        r"\bPMID\s*:?\s*\d+\b",
        " ",
        texto_limpo,
        flags=re.IGNORECASE,
    )

    pmids = {
        str(art.get("pmid", "")).strip()
        for art in artigos
        if art.get("pmid") is not None
    }

    numeros_pergunta = {
        n.replace(",", ".").replace(" ", "").rstrip("%")
        for n in re.findall(r"\b\d+(?:[.,]\d+)?\s*%?", pergunta or "")
    }

    contexto = " ".join(
        f"{art.get('titulo', '')} {art.get('sinopse') or art.get('trecho') or ''}"
        for art in artigos
    )
    contexto_lower = contexto.lower()
    contexto_normalizado = contexto.replace(",", ".").replace(" ", "")

    extenso_en = {
        "1": ("one", "first", "single"),
        "2": ("two", "second", "both", "type ii"),
        "3": ("three", "third"),
        "4": ("four", "fourth"),
        "5": ("five", "fifth"),
        "6": ("six", "sixth"),
        "7": ("seven", "seventh"),
        "8": ("eight", "eighth"),
        "9": ("nine", "ninth"),
        "10": ("ten", "tenth"),
    }

    numeros = set(
        re.findall(r"\b\d+(?:[.,]\d+)?\s*%?", texto_limpo)
    )

    nao_suportados = []
    for numero in sorted(numeros):
        forma_normalizada = numero.replace(",", ".").replace(" ", "")
        base_num = forma_normalizada.rstrip("%")

        if base_num in pmids or base_num in numeros_pergunta:
            continue

        if base_num in extenso_en and "%" not in forma_normalizada:
            if any(p in contexto_lower for p in extenso_en[base_num]):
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
) -> dict:
    pergunta = (pergunta or "").strip()
    if not pergunta:
        raise ErroRAG("Por favor, digite uma pergunta válida.")

    if metodo_busca.lower() not in {"hnsw", "exato"}:
        raise ErroRAG("Método de busca inválido. Use 'hnsw' ou 'exato'.")
    top_k = max(1, min(int(top_k), 10))
    db_path, indices_dir = _resolver_base_padrao(db_path, indices_dir)

    pergunta_busca, traduzida = traduzir_pergunta_busca(pergunta, modelo)

    usou_mock = False
    if Path(db_path).is_file() and (Path(indices_dir) / "metadata.json").is_file():
        artigos, tempo_busca_ms = buscar_artigos_reais(
            pergunta=pergunta_busca,
            metodo_busca=metodo_busca,
            top_k=top_k,
            db_path=db_path,
            indices_dir=indices_dir,
        )
    else:
        usou_mock = True
        tempo_busca_ms = 0.0
        artigos = [
            {
                "pmid": "11832527",
                "titulo": (
                    "Reduction in the incidence of type 2 diabetes with lifestyle "
                    "intervention or metformin"
                ),
                "sinopse": (
                    "In this clinical trial, metformin reduced the incidence of type 2 "
                    "diabetes by 31% compared with placebo in high-risk adults, while "
                    "lifestyle intervention reduced it by 58%."
                ),
                "score": None,
            }
        ]

    if not artigos:
        resposta = (
            "Não encontrei artigos na base que possam ser usados para responder "
            "à pergunta. Tente reformular a pergunta."
        )
        return {
            "resposta": resposta,
            "fontes": [],
            "metodo_busca": metodo_busca,
            "modelo": modelo,
            "tempo_busca_ms": tempo_busca_ms,
            "tempo_llm_s": 0.0,
            "pergunta_busca": pergunta_busca,
            "traduzida": traduzida,
            "resposta_inconclusiva": True,
            "citacoes_invalidas": [],
            "numeros_nao_suportados": [],
            "sem_citacao": True,
            "resposta_truncada": False,
            "sem_resultados": True,
            "modo_teste": usou_mock,
        }

    resultado = gerar_resposta(
        pergunta=pergunta,
        artigos=artigos,
        modelo=modelo,
    )

    texto_bruto = resultado["resposta"]
    texto_bruto = re.sub(
        r"\(?\b(?:artigo|fonte|estudo|refer[êe]ncia|sinopse|doc)\s*#?\s*(\d+)\b\)?",
        r"[\1]",
        texto_bruto,
        flags=re.IGNORECASE,
    )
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
        "metodo_busca": metodo_busca,
        "modelo": resultado["modelo"],
        "tempo_busca_ms": tempo_busca_ms,
        "tempo_llm_s": resultado["tempo_segundos"],
        "pergunta_busca": pergunta_busca,
        "traduzida": traduzida,
        "resposta_inconclusiva": resposta_inconclusiva,
        "citacoes_invalidas": citacoes_invalidas,
        "numeros_nao_suportados": _numeros_nao_suportados(resposta, artigos, pergunta),
        "sem_citacao": sem_citacao,
        "resposta_truncada": resultado["resposta_truncada"],
        "sem_resultados": False,
        "modo_teste": usou_mock,
    }


def responder_pergunta(
    pergunta: str,
    metodo_busca: str = "hnsw",
    modelo: str = "phi3:mini",
    top_k: int = 3,
    db_path: str | None = None,
    indices_dir: str | None = None,
) -> str:
    """
    FUNÇÃO PRINCIPAL PARA O FRONT-END / API (Membro 5).
    Recebe apenas o texto da pergunta (demais parâmetros são opcionais)
    e retorna uma string pronta com resposta, links PubMed e tempos.
    """
    try:
        dados = responder_pergunta_estruturado(
            pergunta=pergunta,
            metodo_busca=metodo_busca,
            modelo=modelo,
            top_k=top_k,
            db_path=db_path,
            indices_dir=indices_dir,
        )
    except ErroRAG as erro:
        return f"Erro no RAG: {erro}"

    fontes_md = "\n".join(
        f"- PMID {f['pmid']}: {f['titulo']} ({f['url']})"
        for f in dados["fontes"]
        if f.get("pmid")
    )
    aviso_mock = (
        "\n[MODO TESTE - base 10k não encontrada]" if dados["modo_teste"] else ""
    )
    return (
        f"{dados['resposta']}\n\n"
        f"Fontes consultadas:\n{fontes_md or 'Nenhuma fonte encontrada.'}\n\n"
        f"---\n"
        f"Busca: SBERT + {dados['metodo_busca']}{aviso_mock} "
        f"({dados['tempo_busca_ms']} ms) | "
        f"LLM: {dados['modelo']} ({dados['tempo_llm_s']} s)"
    )


if __name__ == "__main__":
    pergunta_teste = (
        "What are the first-line pharmacological treatments for type 2 diabetes mellitus?"
    )
    print("Testando pipeline RAG completo...\n")
    print(responder_pergunta(pergunta_teste))