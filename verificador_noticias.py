import os
import re
import time
import textwrap
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
import requests
import pandas as pd

# Configuração da ligação ao Ollama e localização dos dados locais.
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"
AVAILABLE_MODELS = ["llama3.2:3b", "llama3.1:8b", "qwen2.5:7b"]
ACTIVE_MODELS = AVAILABLE_MODELS.copy()
JSONL_PATH = os.path.join("data", "test.jsonl")

# Categorias que o modelo deve utilizar em todas as classificações.
CATEGORIES = ["Economia", "Desporto", "Sci/Tech", "Mundo"]
PROMPT_VARIANTS = ["zero-shot", "few-shot"]

FEW_SHOT_EXAMPLES = """Exemplos:
Notícia: The company reported higher quarterly revenue and increased its profit forecast.
Categoria: Economia

Notícia: The team won the national championship after scoring twice in the final.
Categoria: Desporto

Notícia: Researchers developed a new battery that stores more energy and charges faster.
Categoria: Sci/Tech

Notícia: Foreign ministers signed an agreement to coordinate aid between several countries.
Categoria: Mundo"""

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


def print_combined_confusion_matrix(
    results: pd.DataFrame,
    title: str = "Matriz de confusão comparativa",
) -> None:
    """Mostra as matrizes dos modelos lado a lado, agrupadas por modelo."""
    matrix = pd.crosstab(
        results["Tema_Real"],
        [results["Modelo"], results["Modelo_Escolheu"]],
    ).reindex(
        index=CATEGORIES,
        columns=pd.MultiIndex.from_product([ACTIVE_MODELS, CATEGORIES]),
        fill_value=0,
    )
    display_parts = []
    display_columns = []
    for model_index, model in enumerate(ACTIVE_MODELS):
        display_parts.append(matrix[model])
        display_columns.extend((model, category) for category in CATEGORIES)
        if model_index < len(ACTIVE_MODELS) - 1:
            display_parts.append(
                pd.DataFrame({" ": ["|"] * len(CATEGORIES)}, index=CATEGORIES)
            )
            display_columns.append(("", " "))

    display_matrix = pd.concat(display_parts, axis=1)
    display_matrix.index.name = "Tema real"
    display_matrix.columns = pd.MultiIndex.from_tuples(
        display_columns,
        names=["Modelo", "Tema previsto"],
    )
    print(f"\n{title} (linhas: tema real):")
    print(display_matrix.to_string())


def prompt_expected_category() -> Optional[str]:
    """Pede o tema real para avaliar uma notícia introduzida manualmente."""
    print("\nQual é o tema real da notícia?")
    for index, category in enumerate(CATEGORIES, start=1):
        print(f"{index} - {category}")
    print("0 - Saltar a matriz de confusão")

    while True:
        choice = input("Escolhe uma categoria: ").strip()
        if choice == "0":
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(CATEGORIES):
            return CATEGORIES[int(choice) - 1]
        print("Opção inválida. Escolhe uma categoria de 1 a 4 ou 0 para saltar.")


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


def build_classification_prompt(news_text: str, prompt_variant: str) -> str:
    """Constrói o prompt base ou acrescenta demonstrações para few-shot."""
    prompt = """Analisa o tema principal da notícia abaixo e classifica-a numa única categoria:
- Economia: assuntos financeiros, mercados, empresas, empregos, inflação ou política económica.
- Desporto: acontecimentos desportivos, competições, clubes, atletas ou resultados.
- Sci/Tech: ciência, investigação, tecnologia, IA, informática, espaço ou saúde tecnológica.
- Mundo: política internacional, conflitos, diplomacia, sociedade ou acontecimentos gerais.

Regras:
1. Escolhe a categoria que melhor descreve o tema principal, não apenas uma palavra secundária.
2. Em notícia internacional com impacto económico ou desportivo, prioriza Mundo; em notícia sobre acontecimentos desportivos, prioriza Desporto; em notícias sobre investigação ou tecnologia, prioriza Sci/Tech; em notícias predominantemente financeiras ou empresariais, prioriza Economia.
3. Não uses combinações como "Economia e Mundo".
4. Não incluas justificações, títulos, pontuação ou texto adicional.
5. A resposta deve ser exatamente: Economia, Desporto, Sci/Tech ou Mundo."""

    if prompt_variant == "few-shot":
        prompt = f"{prompt}\n\n{FEW_SHOT_EXAMPLES}"
    elif prompt_variant != "zero-shot":
        raise ValueError(f"Variante de prompt desconhecida: {prompt_variant}")

    return f"""{prompt}

Notícia:
{news_text.strip()}

Categoria:""".strip()


def ask_ollama(
    news_text: str,
    model: Optional[str] = None,
    prompt_variant: str = "zero-shot",
) -> dict:
    if model is None:
        model = MODEL_NAME

    prompt = build_classification_prompt(news_text, prompt_variant)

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


def ask_all_models(
    news_text: str,
    prompt_variant: str = "zero-shot",
) -> dict[str, dict]:
    """Envia a mesma notícia e variante de prompt aos modelos ativos em paralelo."""
    with ThreadPoolExecutor(max_workers=len(ACTIVE_MODELS)) as executor:
        futures = {
            model: executor.submit(ask_ollama, news_text, model, prompt_variant)
            for model in ACTIVE_MODELS
        }
        return {model: future.result() for model, future in futures.items()}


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

    tema_real = prompt_expected_category()
    # Envia a mesma notícia a todos os modelos ativos em paralelo.
    respostas = ask_all_models(texto)
    # Organiza uma linha por modelo para facilitar a comparação.
    tabela = pd.DataFrame([
        {
            "Noticia": texto,
            "Modelo": model,
            "Categoria": res["categoria"],
            "Resposta_Bruta": res["resposta_bruta"],
            "Formato_Limpo": res["formato_limpo"],
            "Tempo_s": res["tempo_s"],
        }
        for model, res in respostas.items()
    ])
    # Mostra o resultado formatado no terminal.
    print()
    print_pretty_table(tabela, text_col="Noticia", line_width=40)
    if tema_real is not None:
        confusion_data = pd.DataFrame([
            {
                "Tema_Real": tema_real,
                "Modelo": model,
                "Modelo_Escolheu": res["categoria"],
            }
            for model, res in respostas.items()
        ])
        print_combined_confusion_matrix(
            confusion_data,
            title="Matriz de confusão comparativa - notícia inserida",
        )


def option_select_active_models():
    """Permite escolher quais modelos disponíveis serão usados nas classificações."""
    print("\n=== Definir Modelos Ativos ===")
    for index, model in enumerate(AVAILABLE_MODELS, start=1):
        status = "ativo" if model in ACTIVE_MODELS else "inativo"
        print(f"{index} - {model} ({status})")
    print("0 - Cancelar")

    raw_selection = input(
        "Escolhe um ou mais números separados por vírgula (ex.: 1,3): "
    ).strip()
    if raw_selection == "0":
        return

    try:
        indexes = [int(value.strip()) for value in raw_selection.split(",")]
        if (
            not indexes
            or len(set(indexes)) != len(indexes)
            or any(index < 1 or index > len(AVAILABLE_MODELS) for index in indexes)
        ):
            raise ValueError
    except ValueError:
        print("Seleção inválida. Indica números distintos dos modelos disponíveis.")
        return

    ACTIVE_MODELS[:] = [AVAILABLE_MODELS[index - 1] for index in indexes]
    print("Modelos ativos: " + " + ".join(ACTIVE_MODELS))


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
    # Classifica cada notícia com os modelos ativos e compara as escolhas.
    for _, r in ag_df.iterrows():
        respostas = ask_all_models(r["noticia"])
        for model, res in respostas.items():
            rows.append({
                "Tema_Real": r["tema_real"],
                "Modelo": model,
                "Modelo_Escolheu": res["categoria"],
                "Acertou": r["tema_real"] == res["categoria"],
                "Tempo_s": res["tempo_s"],
                "Noticia": r["noticia"],
            })

    # Converte os resultados individuais num DataFrame e apresenta uma tabela completa.
    out_df = pd.DataFrame(rows)
    print()
    print_pretty_table(out_df, text_col="Noticia", line_width=38)
    # Mostra uma taxa de acerto separada para cada modelo.
    print(f"\nTaxa de acerto por modelo ({n} notícias aleatórias):")
    for model in ACTIVE_MODELS:
        model_df = out_df[out_df["Modelo"] == model]
        print(f"- {model}: {model_df['Acertou'].mean():.2%}")
    print_combined_confusion_matrix(out_df)


def option_compare_prompt_variants():
    """Compara zero-shot e few-shot sobre a mesma amostra e modelos."""
    print("\n=== Comparar Prompts Zero-shot vs Few-shot ===")
    if not os.path.exists(JSONL_PATH):
        print(f"Ficheiro '{JSONL_PATH}' não encontrado.")
        return

    raw_n = input("Quantas notícias queres comparar? (ex.: 10): ").strip()
    n = int(raw_n) if raw_n.isdigit() and int(raw_n) > 0 else 10
    ag_df = load_agnews_sample(n=n, random_sample=True)
    if ag_df.empty:
        print("O dataset não contém notícias para analisar.")
        return

    rows = []
    for _, news in ag_df.iterrows():
        for prompt_variant in PROMPT_VARIANTS:
            responses = ask_all_models(news["noticia"], prompt_variant)
            for model, result in responses.items():
                rows.append({
                    "Tema_Real": news["tema_real"],
                    "Modelo": model,
                    "Prompt": prompt_variant,
                    "Modelo_Escolheu": result["categoria"],
                    "Acertou": news["tema_real"] == result["categoria"],
                    "Formato_Limpo": result["formato_limpo"],
                    "Tempo_s": result["tempo_s"],
                })

    results = pd.DataFrame(rows)
    summary_rows = []
    for prompt_variant in PROMPT_VARIANTS:
        for model in ACTIVE_MODELS:
            subset = results[
                (results["Prompt"] == prompt_variant)
                & (results["Modelo"] == model)
            ]
            summary_rows.append({
                "Prompt": prompt_variant,
                "Modelo": model,
                "Taxa de acerto": f"{subset['Acertou'].mean():.2%}",
                "Tempo médio (s)": f"{subset['Tempo_s'].mean():.3f}",
                "Respostas válidas": f"{subset['Formato_Limpo'].mean():.2%}",
            })

    print("\nResumo da comparação:")
    print_pretty_table(pd.DataFrame(summary_rows), text_col="Noticia")
    for prompt_variant in PROMPT_VARIANTS:
        print_combined_confusion_matrix(
            results[results["Prompt"] == prompt_variant],
            title=f"Matriz de confusão - {prompt_variant}",
        )


def option_crossover_tests():
    # Apresenta o modo de teste para casos com dois temas potencialmente relevantes.
    print("\n=== Verificação de Cruzamento de Temas (Exemplos Sintéticos) ===")
    rows = []
    # Envia cada caso sintético aos dois modelos e compara as categorias escolhidas.
    for item in CROSSOVER_CASES:
        respostas = ask_all_models(item["texto"])
        for model, res in respostas.items():
            rows.append({
                "Cruzamento": item["cruzamento"],
                "Modelo": model,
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
    # Resume separadamente a taxa de coincidência e o tempo médio de cada modelo.
    print("\nResultado por modelo:")
    for model in ACTIVE_MODELS:
        model_df = df[df["Modelo"] == model]
        print(
            f"- {model}: taxa de coincidência {model_df['Coincide'].mean():.2%}"
            f" | tempo médio {model_df['Tempo_s'].mean():.3f}s"
        )
    print_combined_confusion_matrix(
        df.rename(columns={"Esperado": "Tema_Real"}),
        title="Matriz de confusão comparativa - testes de cruzamento",
    )


def main_menu():
    # Mantém o menu ativo até o utilizador escolher sair.
    while True:
        print("\n==============================")
        print("       MENU PRINCIPAL         ")
        print("==============================")
        print("Modelos ativos: " + " + ".join(ACTIVE_MODELS))
        print("1 - Inserir notícia manualmente")
        print("2 - Analisar dataset AG News (aleatório)")
        print("3 - Testar cruzamento de temas (casos de verificação)")
        print("4 - Definir modelos ativos")
        print("5 - Comparar prompts zero-shot/few-shot")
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
            option_select_active_models()
        elif escolha == "5":
            option_compare_prompt_variants()
        elif escolha == "0":
            print("A sair...")
            break
        else:
            print("Opção inválida. Escolhe 1, 2, 3, 4, 5 ou 0.")


if __name__ == "__main__":
    # Executa o programa pelo menu apenas quando este ficheiro é iniciado diretamente.
    main_menu()