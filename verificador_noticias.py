import os
import re
import time
import textwrap
from typing import Optional
import requests
import pandas as pd

# Configuração da ligação ao Ollama e localização dos dados locais.
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"
AVAILABLE_MODELS = ["llama3.2:3b", "llama3.1:8b"]
JSONL_PATH = os.path.join("data", "test.jsonl")

# Categorias que o modelo deve utilizar em todas as classificações.
CATEGORIES = ["Economia", "Desporto", "Sci/Tech", "Mundo"]

# Converte nomes escritos pelo modelo ou provenientes do dataset para uma categoria oficial.
NORMALIZE_MAP = {
    "economia": "Economia",
    "business": "Economia",
    "bussiness": "Economia",
    "desporto": "Desporto",
    "sports": "Desporto",
    "sport": "Desporto",
    "sci/tech": "Sci/Tech",
    "science": "Sci/Tech",
    "tech": "Sci/Tech",
    "ciência e tecnologia": "Sci/Tech",
    "ciencia e tecnologia": "Sci/Tech",
    "mundo": "Mundo",
    "world": "Mundo",
    "assuntos mundiais": "Mundo",
    "etc": "Mundo",
}

# Associa os identificadores numéricos de rótulo do AG News às categorias oficiais.
AGNEWS_INDEX_MAP = {
    1: "Mundo",
    2: "Desporto",
    3: "Economia",
    4: "Sci/Tech",
    0: "Mundo",
}

# Casos sintéticos usados para testar notícias que combinam dois temas diferentes.
CROSSOVER_CASES = [
    {
        "cruzamento": "Desporto vs. Economia",
        "tema_esperado": "Desporto",
        "texto": "O clube fechou a contratação do avançado por 85 milhões de euros e previu aumento de vendas de camisolas.",
    },
    {
        "cruzamento": "Economia vs. Desporto",
        "tema_esperado": "Economia",
        "texto": "A liga de futebol vendeu os direitos televisivos por 1,2 mil milhões de euros e as ações do grupo subiram 6%.",
    },
    {
        "cruzamento": "Economia vs. Sci/Tech",
        "tema_esperado": "Economia",
        "texto": "A fabricante de semicondutores anunciou queda na margem de lucro trimestral apesar da forte procura por chips de IA.",
    },
    {
        "cruzamento": "Sci/Tech vs. Economia",
        "tema_esperado": "Sci/Tech",
        "texto": "Investigadores criaram um novo processador quântico que reduz o consumo energético em 40% nos centros de dados.",
    },
    {
        "cruzamento": "Mundo vs. Economia",
        "tema_esperado": "Mundo",
        "texto": "Cimeira diplomática entre vários países termina com acordo sobre rotas marítimas e tarifas comerciais.",
    },
    {
        "cruzamento": "Mundo vs. Desporto",
        "tema_esperado": "Mundo",
        "texto": "Delegações diplomáticas e comités olímpicos reuniram-se para debater a realização de provas internacionais em zona de tensão.",
    },
    {
        "cruzamento": "Mundo vs. Sci/Tech",
        "tema_esperado": "Mundo",
        "texto": "Agências espaciais de vários países assinaram tratado internacional sobre regulação de satélites em órbita.",
    },
]


def print_pretty_table(df: pd.DataFrame, text_col: str = "Noticia", line_width: int = 38):
    """Mostra o texto completo em múltiplas linhas e separa cada registo com linhas horizontais."""
    # Copia o DataFrame para não alterar os dados originais ao formatar o texto.
    view_df = df.copy()
    if text_col in view_df.columns:
        # Quebra o conteúdo da coluna selecionada em várias linhas com a largura indicada.
        view_df[text_col] = view_df[text_col].astype(str).apply(
            lambda s: textwrap.fill(s, width=line_width)
        )

    try:
        # Usa a biblioteca tabulate, quando disponível, para apresentar uma tabela com grelha.
        from tabulate import tabulate
        print(
            tabulate(
                view_df,
                headers="keys",
                tablefmt="grid",
                showindex=False,
                maxcolwidths=None,
            )
        )
    except ImportError:
        # Caso tabulate não esteja instalado, configura o pandas e usa uma tabela textual simples.
        pd.set_option("display.max_columns", None)
        pd.set_option("display.expand_frame_repr", False)
        pd.set_option("display.width", 1000)
        print(view_df.to_string(index=False))


def normalize_category(raw_text: str) -> str:
    """Garante sempre UMA única categoria válida (nunca devolve duas)."""
    # Texto vazio não fornece contexto suficiente, pelo que recebe a categoria de segurança "Mundo".
    if not raw_text:
        return "Mundo"

    # Remove espaços laterais e normaliza maiúsculas para facilitar a comparação.
    cleaned = raw_text.strip().lower()

    # Primeiro tenta correspondência exata com os nomes conhecidos.
    for key, cat in NORMALIZE_MAP.items():
        if cleaned == key:
            return cat

    # Depois procura palavras completas no texto para aceitar respostas com texto adicional.
    for key, cat in NORMALIZE_MAP.items():
        pattern = r"(?<!\w)" + re.escape(key) + r"(?!\w)"
        if re.search(pattern, cleaned):
            return cat

    # Qualquer resposta desconhecida recebe "Mundo" como categoria padrão segura.
    return "Mundo"


def ask_ollama(news_text: str, model: Optional[str] = None) -> dict:
    if model is None:
        model = MODEL_NAME

    # Constrói instruções obrigando o modelo a responder apenas com uma categoria válida.
    prompt = f"""Classifica a notícia numa ÚNICA categoria entre: Economia, Desporto, Sci/Tech, Mundo.
Nunca escrevas duas categorias nem explicações. Responde apenas com o nome exato da categoria.

Notícia:
{news_text.strip()}

Categoria:""".strip()

    # Define o modelo, a pergunta, o modo de resposta e opções deterministas para a geração.
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 8,
        },
    }

    # Mede a duração da chamada à API local do Ollama.
    t0 = time.perf_counter()
    try:
        # Envia a notícia ao Ollama e solicita o erro HTTP em caso de falha.
        resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
        resp.raise_for_status()
        # Extrai o texto devolvido pelo modelo e remove espaços à volta.
        raw = resp.json().get("response", "").strip()
    except Exception as exc:
        # Conserva uma descrição da falha para apresentar ao utilizador e diagnósticos.
        raw = f"ERRO: {exc}"

    # Calcula o tempo decorrido e transforma a resposta textual numa categoria oficial.
    dt = round(time.perf_counter() - t0, 3)
    chosen = normalize_category(raw)
    # Regista separadamente se o modelo respondeu exatamente com um dos nomes oficiais.
    clean_format = raw in CATEGORIES

    # Devolve o resultado normalizado, a resposta original e os dados de avaliação.
    return {
        "categoria": chosen,
        "resposta_bruta": raw,
        "formato_limpo": clean_format,
        "tempo_s": dt,
    }


def load_agnews_sample(n: int = 10, random_sample: bool = True) -> pd.DataFrame:
    """Carrega n notícias do AG News (data/test.jsonl), aleatórias por defeito."""
    # Se o ficheiro não existir, devolve um DataFrame vazio em vez de interromper o programa.
    if not os.path.exists(JSONL_PATH):
        return pd.DataFrame()

    # Lê o JSON Lines e identifica a coluna de texto e a coluna de rótulo por nome ou posição.
    df = pd.read_json(JSONL_PATH, lines=True)
    text_col = "text" if "text" in df.columns else df.columns[-1]
    label_col = "label" if "label" in df.columns else df.columns[0]

    # Limita o tamanho da amostra ao número real de linhas disponível.
    n_rows = min(n, len(df))
    # Escolhe linhas aleatórias ou pega as primeiras linhas, conforme o parâmetro recebido.
    sample = df.sample(n=n_rows).copy() if random_sample else df.head(n_rows).copy()
    # Cria uma coluna única com o texto da notícia.
    sample["noticia"] = sample[text_col].astype(str)
    # Converte cada rótulo numérico ou textual do AG News numa categoria oficial.
    sample["tema_real"] = sample[label_col].map(
        lambda x: AGNEWS_INDEX_MAP.get(int(x), "Mundo")
        if str(x).isdigit()
        else normalize_category(str(x))
    )
    # Retorna apenas as colunas necessárias para análise posterior.
    return sample[["noticia", "tema_real"]]


def option_insert_news():
    # Apresenta o modo de classificação de uma notícia fornecida pelo utilizador.
    print("\n=== Inserir Notícia Manualmente ===")
    # Solicita o texto e remove espaços vazios antes e depois.
    texto = input("Escreve ou cola a notícia: ").strip()
    if not texto:
        print("A notícia está vazia.")
        return

    # Envia o texto para o Ollama e obtém a categoria normalizada.
    res = ask_ollama(texto)
    # Organiza os dados da notícia e da resposta numa única linha de tabela.
    tabela = pd.DataFrame([
        {
            "Noticia": texto,
            "Categoria": res["categoria"],
            "Resposta_Bruta": res["resposta_bruta"],
            "Formato_Limpo": res["formato_limpo"],
            "Tempo_s": res["tempo_s"],
        }
    ])
    # Mostra o resultado formatado no terminal.
    print()
    print_pretty_table(tabela, text_col="Noticia", line_width=40)


def option_analyze_dataset():
    # Apresenta o modo de avaliação automática numa amostra do AG News.
    print("\n=== Analisar Dataset AG News (Amostra Aleatória) ===")
    # Impede a análise se o ficheiro de dados não estiver disponível.
    if not os.path.exists(JSONL_PATH):
        print(f"Ficheiro '{JSONL_PATH}' não encontrado.")
        return

    # Pede o tamanho da amostra e usa 10 como valor predefinido para entradas inválidas.
    raw_n = input("Quantas notícias aleatórias queres analisar? (ex.: 10): ").strip()
    n = int(raw_n) if raw_n.isdigit() and int(raw_n) > 0 else 10

    # Obtém aleatoriamente as notícias do dataset local.
    ag_df = load_agnews_sample(n=n, random_sample=True)
    rows = []
    # Classifica cada notícia e compara o tema real com a escolha do modelo.
    for _, r in ag_df.iterrows():
        res = ask_ollama(r["noticia"])
        rows.append({
            "Tema_Real": r["tema_real"],
            "Modelo_Escolheu": res["categoria"],
            "Acertou": r["tema_real"] == res["categoria"],
            "Tempo_s": res["tempo_s"],
            "Noticia": r["noticia"],
        })

    # Converte os resultados individuais num DataFrame e apresenta uma tabela completa.
    out_df = pd.DataFrame(rows)
    print()
    print_pretty_table(out_df, text_col="Noticia", line_width=38)
    # Calcula a proporção de classificações corretas sobre todas as notícias analisadas.
    print(f"\nTaxa de acerto ({len(out_df)} notícias aleatórias): {out_df['Acertou'].mean():.2%}")


def option_crossover_tests():
    # Apresenta o modo de teste para casos com dois temas potencialmente relevantes.
    print("\n=== Verificação de Cruzamento de Temas (Exemplos Sintéticos) ===")
    rows = []
    # Envia cada caso sintético ao modelo e compara a categoria escolhida com a esperada.
    for item in CROSSOVER_CASES:
        res = ask_ollama(item["texto"])
        rows.append({
            "Cruzamento": item["cruzamento"],
            "Esperado": item["tema_esperado"],
            "Modelo_Escolheu": res["categoria"],
            "Coincide": res["categoria"] == item["tema_esperado"],
            "Tempo_s": res["tempo_s"],
            "Noticia": item["texto"],
        })

    # Organiza e apresenta todos os casos de cruzamento.
    df = pd.DataFrame(rows)
    print()
    print_pretty_table(df, text_col="Noticia", line_width=38)
    # Resume a taxa de coincidência e o tempo médio gasto em cada chamada.
    print(f"\nTaxa de coincidência: {df['Coincide'].mean():.2%} | Tempo médio: {df['Tempo_s'].mean():.3f}s")


def option_select_model():
    global MODEL_NAME

    print("\n=== Selecionar Modelo Ollama ===")
    for index, model in enumerate(AVAILABLE_MODELS, start=1):
        print(f"{index} - {model}")
    print("0 - Cancelar")

    escolha = input("Escolhe um modelo: ").strip()
    if escolha.isdigit() and 1 <= int(escolha) <= len(AVAILABLE_MODELS):
        MODEL_NAME = AVAILABLE_MODELS[int(escolha) - 1]
        print(f"Modelo selecionado: {MODEL_NAME}")
    elif escolha != "0":
        print("Opção inválida.")


def main_menu():
    # Mantém o menu ativo até o utilizador escolher sair.
    while True:
        print("\n==============================")
        print("       MENU PRINCIPAL         ")
        print("==============================")
        print(f"Modelo atual: {MODEL_NAME}")
        print("1 - Inserir notícia manualmente")
        print("2 - Analisar dataset AG News (aleatório)")
        print("3 - Testar cruzamento de temas (casos de verificação)")
        print("4 - Selecionar modelo Ollama")
        print("0 - Sair")
        escolha = input("Escolhe uma opção: ").strip()

        # Encaminha a escolha para a respetiva funcionalidade.
        if escolha == "1":
            option_insert_news()
        elif escolha == "2":
            option_analyze_dataset()
        elif escolha == "3":
            option_crossover_tests()
        elif escolha == "4":
            option_select_model()
        elif escolha == "0":
            print("A sair...")
            break
        else:
            print("Opção inválida. Escolhe 1, 2, 3 ou 0.")


if __name__ == "__main__":
    # Executa o programa pelo menu apenas quando este ficheiro é iniciado diretamente.
    main_menu()