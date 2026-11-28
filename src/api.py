from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import ollama

from rag_llm import ErroRAG, responder_pergunta_estruturado

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="PubMed Assistant API",
    description="API para o sistema de perguntas e respostas com RAG.",
    version="1.1.0"
)

# Permite a comunicação com o frontend durante o desenvolvimento.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PerguntaRequest(BaseModel):
    pergunta: str = Field(min_length=1)
    metodo_busca: Literal["hnsw", "exato"] = "hnsw"
    modelo: str = "phi3:mini"
    top_k: int = Field(default=3, ge=1, le=10)


app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)


@app.get("/", include_in_schema=False)
def raiz():
    return RedirectResponse("/chat")


@app.get("/chat", include_in_schema=False)
def pagina_chat():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC_DIR / "images" / "chatbot.ico", media_type="image/x-icon")


def _campo(obj, chave):
    if isinstance(obj, dict):
        return obj.get(chave)
    return getattr(obj, chave, None)


@app.get("/modelos")
def listar_modelos():
    try:
        resposta = ollama.list()
    except Exception as erro:
        raise HTTPException(
            status_code=503,
            detail=f"Não foi possível listar os modelos do Ollama: {erro}"
        )

    itens = _campo(resposta, "models") or []
    nomes = sorted({
        _campo(m, "model") or _campo(m, "name")
        for m in itens
        if (_campo(m, "model") or _campo(m, "name"))
    })

    padrao = "phi3:mini" if "phi3:mini" in nomes else (nomes[0] if nomes else None)
    return {"modelos": nomes, "padrao": padrao}


@app.post("/perguntar")
def perguntar(request: PerguntaRequest):
    """
    Devolve a resposta separada das fontes e dos tempos, para o front
    poder mostrar cada parte do jeito certo:

    {
      "resposta": str,
      "fontes": [{rank, pmid, titulo, trecho, score, url}],
      "metodo_busca": "hnsw" | "exato",
      "modelo": str,
      "tempo_busca_ms": float,
      "tempo_llm_s": float,
      "pergunta_busca": str,          # pergunta usada na busca (em inglês, se traduzida)
      "traduzida": bool,
      "resposta_inconclusiva": bool,  # os artigos não respondem à pergunta
      "citacoes_invalidas": [str],
      "numeros_nao_suportados": [str],
      "sem_citacao": bool
    }
    """
    pergunta = request.pergunta.strip()

    if not pergunta:
        raise HTTPException(
            status_code=400,
            detail="A pergunta não pode estar vazia."
        )

    try:
        return responder_pergunta_estruturado(
            pergunta=pergunta,
            metodo_busca=request.metodo_busca,
            modelo=request.modelo,
            top_k=request.top_k
        )
    except ErroRAG as erro:
        raise HTTPException(status_code=503, detail=str(erro))