# Verificador de Notícias

Aplicação de linha de comandos para classificar notícias com modelos locais servidos pelo Ollama. As categorias são **Economia**, **Desporto**, **Sci/Tech** e **Mundo**.

## Modelos

O programa permite comparar estes modelos:

- `llama3.2:3b`
- `llama3.1:8b`
- `qwen2.5:7b`

Por defeito, os três estão ativos. No menu, a opção **4 - Definir modelos ativos** permite escolher um ou mais modelos. Os modelos escolhidos têm de estar instalados no Ollama.

## Requisitos

- Python instalado.
- [Ollama](https://ollama.com/) instalado e em execução.

## Instalação

Na pasta do projeto, abre o PowerShell e executa:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install requests pandas tabulate
ollama pull llama3.2:3b
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
```

Se o PowerShell impedir a ativação do ambiente virtual, executa o programa diretamente com `.\.venv\Scripts\python.exe verificador_noticias.py`.

Se o serviço Ollama não estiver ativo, abre a aplicação Ollama. Em alternativa, inicia `ollama serve` num terminal e executa o programa noutro.

## Iniciar

Com o ambiente virtual ativado e os modelos transferidos:

```powershell
python verificador_noticias.py
```

## Opções do menu

1. **Inserir notícia manualmente** — classifica a notícia com os modelos ativos. Para calcular a matriz de confusão, indica o tema real ou escolhe saltar essa matriz.
2. **Analisar dataset AG News** — classifica uma amostra aleatória e apresenta taxa de acerto e matriz de confusão comparativa.
3. **Testar cruzamento de temas** — avalia sete exemplos sintéticos com categorias esperadas e apresenta taxa de coincidência, tempo médio e matriz de confusão.
4. **Definir modelos ativos** — seleciona quais modelos serão usados nas classificações seguintes.
5. **Comparar prompts zero-shot/few-shot** — avalia as mesmas notícias e os mesmos modelos com as duas variantes. Apresenta taxa de acerto, tempo médio, percentagem de respostas no formato esperado e uma matriz de confusão por variante.
0. **Sair**.

O prompt **zero-shot** contém instruções e definições das categorias, sem exemplos resolvidos. O **few-shot** acrescenta quatro exemplos rotulados, um por categoria. Ambas as variantes usam temperatura `0.0`.

## Dataset

A opção de análise lê `data/test.jsonl`, com 7 600 registos e quatro categorias equilibradas. O programa usa a coluna `description` como texto da notícia e converte o rótulo original do AG News para as categorias apresentadas acima. O dataset está em inglês; a aplicação não usa `data/train.jsonl`.

Fonte e referência do dataset: [AG News Dataset (Hugging Face)](https://huggingface.co/datasets/sh0416/ag_news).

## Avaliação e dependências

As matrizes de confusão são calculadas com `pandas.crosstab`; o projeto não depende do scikit-learn. O tempo apresentado é o decorrido em cada pedido ao Ollama, incluindo a latência do serviço local.
