# Verificador de Notícias

Aplicação de linha de comandos que classifica notícias com um modelo de linguagem local através do Ollama. As categorias são **Economia**, **Desporto**, **Sci/Tech** e **Mundo**.

## Requisitos

- Python instalado.
- [Ollama](https://ollama.com/) instalado e em execução.
- O modelo `llama3.2:3b` transferido no Ollama.

O programa compara também `llama3.1:8b` e `qwen2.5:7b`; transfira ambos conforme indicado abaixo.

## Instalação

Na pasta do projeto, abra o PowerShell e execute:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install requests pandas tabulate
ollama pull llama3.2:3b
```

Se o PowerShell impedir a ativação do ambiente virtual, executar o programa diretamente com `.\.venv\Scripts\python.exe verificador_noticias.py`.

Para utilizar os modelos adicionais:

```powershell
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
```

## Iniciar

Com o ambiente virtual ativado e o Ollama em execução:

```powershell
python verificador_noticias.py
```

No menu, é possível classificar uma notícia introduzida manualmente, analisar uma amostra aleatória do dataset, testar exemplos com temas cruzados, escolher os modelos ativos ou comparar prompts zero-shot e few-shot. A comparação de prompts usa a mesma amostra para ambas as variantes e apresenta acurácia, tempo médio, formato válido e matrizes de confusão por variante.

## Dataset

A opção de análise do dataset lê `data/test.jsonl`. O ficheiro `data/train.jsonl` também está incluído no projeto, mas não é utilizado pelo programa atualmente.
