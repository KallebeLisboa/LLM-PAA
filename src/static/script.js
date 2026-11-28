const form = document.getElementById("chat-form");
const input = document.getElementById("question-input");
const messages = document.getElementById("chat-messages");
const sendButton = document.getElementById("send-button");
const clearButton = document.getElementById("clear-button");
const metodoSelect = document.getElementById("metodo-busca");
const topKSelect = document.getElementById("top-k");
const modeloSelect = document.getElementById("modelo-llm");
const welcomeTemplate = document.getElementById("welcome-template");
const themeButton = document.getElementById("theme-button");
const historyList = document.getElementById("history-list");
const statPerguntas = document.getElementById("stat-perguntas");
const statBusca = document.getElementById("stat-busca");
const statLlm = document.getElementById("stat-llm");

const ROTULO_METODO = {
    hnsw: "HNSW",
    exato: "Cosseno exato"
};

let carregando = false;
let totalPerguntas = 0;

function atualizarRotuloDoTema(tema) {
    const rotulo = tema === "dark" ? "Mudar para o modo claro" : "Mudar para o modo escuro";
    themeButton.title = rotulo;
    themeButton.setAttribute("aria-label", rotulo);
}

function aplicarTema(tema) {
    document.documentElement.setAttribute("data-theme", tema);
    atualizarRotuloDoTema(tema);
    try {
        localStorage.setItem("tema", tema);
    } catch {
    }
}

themeButton.addEventListener("click", () => {
    const atual = document.documentElement.getAttribute("data-theme");
    aplicarTema(atual === "dark" ? "light" : "dark");
});

atualizarRotuloDoTema(document.documentElement.getAttribute("data-theme"));

function criar(tag, classe, texto) {
    const elemento = document.createElement(tag);
    if (classe) elemento.className = classe;
    if (texto !== undefined) elemento.textContent = texto;
    return elemento;
}

function formatarNumero(valor, casas) {
    return Number(valor).toLocaleString("pt-BR", {
        minimumFractionDigits: casas,
        maximumFractionDigits: casas
    });
}

function rolarParaOFim() {
    messages.scrollTop = messages.scrollHeight;
}

const conversas = [];
let conversaAtual = null;

function ativarConversa(conversa) {
    conversaAtual = conversa;
    conversas.forEach((c) => {
        c.el.hidden = c !== conversa;
        if (c.grupo) c.grupo.classList.toggle("ativa", c === conversa);
    });
}

function novaConversa() {
    const el = criar("div", "conversa");
    el.appendChild(welcomeTemplate.content.cloneNode(true));
    messages.appendChild(el);

    const conversa = { numero: conversas.length + 1, el, grupo: null, lista: null, perguntas: 0 };
    conversas.push(conversa);
    ativarConversa(conversa);
    messages.scrollTop = 0;
}

function definirCarregando(valor) {
    carregando = valor;
    sendButton.disabled = valor;
    metodoSelect.disabled = valor;
    topKSelect.disabled = valor;
    modeloSelect.disabled = valor;
}

function ajustarAlturaDoCampo() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 150) + "px";
}

function adicionarMensagem(tipo) {
    const welcome = conversaAtual.el.querySelector(".welcome");
    if (welcome) welcome.remove();

    const mensagem = criar("div", `message ${tipo}`);
    const conteudo = criar("div", "message-content");
    if (tipo === "assistant") {
        const avatar = criar("img", "avatar");
        avatar.src = "/static/images/chatbot.png?v=4";
        avatar.alt = "";
        mensagem.append(avatar, conteudo);
    } else {
        mensagem.append(conteudo, criar("span", "avatar avatar-user", "Eu"));
    }
    conversaAtual.el.appendChild(mensagem);
    rolarParaOFim();

    return conteudo;
}

function adicionarMensagemUsuario(texto) {
    const conteudo = adicionarMensagem("user");
    conteudo.textContent = texto;
    return conteudo.parentElement;
}

//mostra a animação de carregamento e retorna uma função para parar o contador de tempo
function iniciarCarregamento(conteudo) {
    conteudo.classList.add("loading");

    const pontos = criar("span", "dots");
    pontos.append(criar("span"), criar("span"), criar("span"));
    const texto = criar("span", "loading-text", "Buscando artigos e gerando a resposta…");
    conteudo.replaceChildren(pontos, texto);

    const inicio = performance.now();
    const timer = setInterval(() => {
        const segundos = Math.floor((performance.now() - inicio) / 1000);
        texto.textContent = `Buscando artigos e gerando a resposta… ${segundos} s`;
    }, 500);

    return () => clearInterval(timer);
}

function criarCartaoDeFonte(fonte) {
    const cartao = criar("article", "fonte");

    const topo = criar("div", "fonte-topo");
    topo.appendChild(criar("span", "fonte-rank", `#${fonte.rank}`));

    const titulo = fonte.titulo || `PMID ${fonte.pmid}`;
    const urlSegura = typeof fonte.url === "string"
        && fonte.url.startsWith("https://pubmed.ncbi.nlm.nih.gov/");

    if (urlSegura) {
        const link = criar("a", "fonte-titulo", titulo);
        link.href = fonte.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        topo.appendChild(link);
    } else {
        topo.appendChild(criar("span", "fonte-titulo", titulo));
    }
    cartao.appendChild(topo);

    const meta = criar("div", "fonte-meta");
    if (fonte.pmid) meta.appendChild(criar("span", "badge", `PMID ${fonte.pmid}`));
    if (fonte.citada) meta.appendChild(criar("span", "badge badge-citada", "citada na resposta"));
    if (typeof fonte.score === "number") {
        meta.appendChild(
            criar("span", "badge badge-destaque", `similaridade ${formatarNumero(fonte.score * 100, 1)}%`)
        );
    }
    cartao.appendChild(meta);

    if (fonte.trecho) {
        const detalhes = criar("details", "fonte-trecho");
        detalhes.appendChild(criar("summary", null, "Ver trecho do artigo"));
        detalhes.appendChild(criar("p", null, fonte.trecho));
        cartao.appendChild(detalhes);
    }

    return cartao;
}

function fontePorReferencia(fontes, numero) {
    if (!Array.isArray(fontes)) return null;
    return fontes.find((f, i) => (f.ref ?? i + 1) === numero) || null;
}

function urlDePubmedValida(fonte) {
    return !!fonte && typeof fonte.url === "string"
        && fonte.url.startsWith("https://pubmed.ncbi.nlm.nih.gov/");
}

function criarTextoComCitacoes(texto, fontes) {
    const paragrafo = criar("p", "resposta-texto");
    const partes = texto.split(/\[(\d+)\]/);   // [texto, n, texto, n, ...]
    partes.forEach((parte, i) => {
        if (i % 2 === 0) {
            if (parte) paragrafo.appendChild(document.createTextNode(parte));
            return;
        }
        const numero = Number(parte);
        const fonte = fontePorReferencia(fontes, numero);
        const rotulo = `[${numero}]`;
        if (urlDePubmedValida(fonte)) {
            const link = criar("a", "citacao-ref", rotulo);
            link.href = fonte.url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            link.title = `PMID ${fonte.pmid} – ${fonte.titulo}`;
            paragrafo.appendChild(link);
        } else {
            paragrafo.appendChild(criar("span", "citacao-ref", rotulo));
        }
    });
    return paragrafo;
}

function expandirCitacoes(texto, fontes) {
    return texto.replace(/\[(\d+)\]/g, (_, n) => {
        const fonte = fontePorReferencia(fontes, Number(n));
        return fonte ? `(PMID ${fonte.pmid} – ${fonte.titulo})` : `[${n}]`;
    });
}

function renderizarResposta(conteudo, dados) {
    conteudo.classList.remove("loading");
    conteudo.replaceChildren();

    if (dados.sem_resultados || dados.resposta_inconclusiva) conteudo.classList.add("sem-resultados");
    conteudo.appendChild(criarTextoComCitacoes(dados.resposta, dados.fontes));

    if (Array.isArray(dados.numeros_nao_suportados) && dados.numeros_nao_suportados.length > 0) {
        conteudo.appendChild(criar(
            "p", "aviso-citacao",
            `Atenção: a resposta menciona ${dados.numeros_nao_suportados.join(", ")}, que não aparece nos `
            + "artigos recuperados. Pode ser um valor inventado pelo modelo; confira nas fontes."
        ));
    }

    if (dados.sem_citacao && !dados.resposta_inconclusiva) {
        conteudo.appendChild(criar(
            "p", "aviso-citacao",
            "Atenção: o modelo não indicou de qual artigo tirou a informação. Confira nas fontes antes de confiar na resposta."
        ));
    }

    if (dados.resposta_truncada) {
        conteudo.appendChild(criar(
            "p", "aviso-citacao",
            "Atenção: o modelo entrou em repetição e a resposta foi cortada. Envie de novo ou escolha outro modelo."
        ));
    }

    if (Array.isArray(dados.citacoes_invalidas) && dados.citacoes_invalidas.length > 0) {
        conteudo.appendChild(criar(
            "p", "aviso-citacao",
            `Atenção: o modelo citou ${dados.citacoes_invalidas.join(", ")}, que não está entre os artigos `
            + "recuperados. A citação foi removida do texto; confira as fontes abaixo."
        ));
    }

    if (Array.isArray(dados.fontes) && dados.fontes.length > 0) {
        const secao = criar("section", "fontes");
        secao.appendChild(criar(
            "h3", "fontes-titulo",
            dados.resposta_inconclusiva
                ? "Artigos mais próximos encontrados (não respondem à pergunta)"
                : "Fontes consultadas"
        ));
        dados.fontes.forEach((fonte) => secao.appendChild(criarCartaoDeFonte(fonte)));
        conteudo.appendChild(secao);
    }

    const rodape = criar("div", "tempos");
    const metodo = ROTULO_METODO[dados.metodo_busca] || dados.metodo_busca;
    rodape.appendChild(
        criar("span", "badge", `Busca: ${metodo} · ${formatarNumero(dados.tempo_busca_ms, 1)} ms`)
    );
    if (dados.traduzida && dados.pergunta_busca) {
        const traducao = criar("span", "badge badge-destaque", "Buscado em inglês");
        traducao.title = dados.pergunta_busca;
        rodape.appendChild(traducao);
        rodape.appendChild(criar("span", "badge badge-traducao", dados.pergunta_busca));
    }
    rodape.appendChild(
        criar("span", "badge", dados.sem_resultados
            ? "LLM: não utilizado"
            : `LLM: ${dados.modelo} · ${formatarNumero(dados.tempo_llm_s, 1)} s`)
    );
    if (dados.modo_teste) {
        rodape.appendChild(criar("span", "badge badge-aviso", "Modo teste: base 10k não encontrada"));
    }

    const copiar = criar("button", "ghost-button copiar", "Copiar resposta");
    copiar.type = "button";
    copiar.addEventListener("click", async () => {
        try {
            await navigator.clipboard.writeText(expandirCitacoes(dados.resposta, dados.fontes));
            copiar.textContent = "Copiado!";
        } catch {
            copiar.textContent = "Não foi possível copiar";
        }
        setTimeout(() => { copiar.textContent = "Copiar resposta"; }, 1500);
    });
    rodape.appendChild(copiar);

    conteudo.appendChild(rodape);
}

function renderizarErro(conteudo, texto) {
    conteudo.classList.remove("loading");
    conteudo.classList.add("erro");
    conteudo.textContent = texto;
}

function registrarNoHistorico(pergunta, alvo, conversa) {
    totalPerguntas += 1;
    statPerguntas.textContent = totalPerguntas;

    const vazio = historyList.querySelector(".empty");
    if (vazio) vazio.remove();

    if (!conversa.grupo) {
        const grupo = criar("li", "history-grupo");
        grupo.appendChild(criar("span", "history-grupo-titulo", `Conversa ${conversa.numero}`));
        conversa.lista = criar("ul", "history-sublista");
        grupo.appendChild(conversa.lista);
        conversa.grupo = grupo;
        conversa.grupo.classList.toggle("ativa", conversa === conversaAtual);
        historyList.prepend(grupo);
    }
    conversa.perguntas += 1;

    const item = criar("li");
    const botao = criar("button", "history-item", pergunta);
    botao.type = "button";
    botao.title = pergunta;
    botao.addEventListener("click", () => {
        ativarConversa(conversa);
        alvo.scrollIntoView({ behavior: "smooth", block: "start" });
        alvo.classList.remove("destacada");
        void alvo.offsetWidth; 
        alvo.classList.add("destacada");
        setTimeout(() => alvo.classList.remove("destacada"), 1800);
    });
    item.appendChild(botao);
    conversa.lista.appendChild(item);
}

function atualizarEstatisticas(dados) {
    statBusca.textContent = `${formatarNumero(dados.tempo_busca_ms, 1)} ms`;
    statLlm.textContent = dados.sem_resultados
        ? "não usado"
        : `${formatarNumero(dados.tempo_llm_s, 1)} s`;
}

async function enviarPergunta(pergunta) {
    if (carregando || !pergunta) return;

    const conversa = conversaAtual;
    const mensagemUsuario = adicionarMensagemUsuario(pergunta);
    registrarNoHistorico(pergunta, mensagemUsuario, conversa);
    input.value = "";
    ajustarAlturaDoCampo();
    definirCarregando(true);

    const conteudo = adicionarMensagem("assistant");
    const pararContador = iniciarCarregamento(conteudo);

    try {
        const response = await fetch("/perguntar", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                pergunta: pergunta,
                metodo_busca: metodoSelect.value,
                modelo: modeloSelect.value,
                top_k: Number(topKSelect.value)
            })
        });

        if (!response.ok) {
            let detalhe = "";
            try {
                const erro = await response.json();
                if (typeof erro.detail === "string") detalhe = erro.detail;
            } catch {
            }
            throw new Error(detalhe || `Erro HTTP: ${response.status}`);
        }

        const dados = await response.json();
        pararContador();
        renderizarResposta(conteudo, dados);
        atualizarEstatisticas(dados);

    } catch (error) {
        pararContador();
        renderizarErro(
            conteudo,
            "Não foi possível obter uma resposta. Verifique se a API e o Ollama estão em execução. "
            + `(${error.message})`
        );
        console.error(error);

    } finally {
        definirCarregando(false);
        input.focus();
        rolarParaOFim();
    }
}

form.addEventListener("submit", (event) => {
    event.preventDefault();
    enviarPergunta(input.value.trim());
});

// Enter envia; Shift + Enter quebra a linha.
input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        form.requestSubmit();
    }
});

input.addEventListener("input", ajustarAlturaDoCampo);

// Clique nos exemplos da tela inicial.
messages.addEventListener("click", (event) => {
    const chip = event.target.closest(".chip");
    if (chip) enviarPergunta(chip.dataset.q);
});

clearButton.addEventListener("click", () => {
    if (carregando) return;

    if (conversaAtual.perguntas > 0) novaConversa();
    input.focus();
});

// Preenche o seletor com os modelos instalados no Ollama.
// Se a API não responder, fica só o phi3:mini que já está no HTML.
async function carregarModelos() {
    try {
        const response = await fetch("/modelos");
        if (!response.ok) return;

        const dados = await response.json();
        if (!Array.isArray(dados.modelos) || dados.modelos.length === 0) return;

        modeloSelect.replaceChildren(
            ...dados.modelos.map((nome) => {
                const opcao = criar("option", null, nome);
                opcao.value = nome;
                return opcao;
            })
        );
        if (dados.padrao) modeloSelect.value = dados.padrao;
    } catch (error) {
        console.error(error);
    }
}

novaConversa();
carregarModelos();