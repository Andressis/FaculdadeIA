# Perfis de Fluxo Escolar dos Municípios do Paraná

Projeto Integrador de Inteligência Artificial (AV3 — Gran Faculdade).

O projeto usa **aprendizado de máquina não supervisionado (K-Means)** para agrupar os municípios do Paraná conforme os indicadores de fluxo escolar do **INEP** (2025, com comparação a 2024).

## Indicadores usados

- Reprovação nos anos iniciais, anos finais e ensino médio
- Abandono no ensino médio
- Distorção idade-série nos anos iniciais, anos finais e ensino médio

## Grupos encontrados (K = 3)

| Grupo | Perfil |
|---|---|
| Fluxo regular | Menor reprovação e menor distorção idade-série em todas as etapas |
| Defasagem de idade | Maior distorção idade-série, com reprovação baixa nos anos finais e no médio |
| Reprovação e abandono no fim da trajetória | Maior reprovação nos anos finais e no médio e maior abandono no médio |

A escolha de K foi validada com silhueta, Davies-Bouldin, Calinski-Harabasz e estabilidade. O PCA é usado para visualizar os grupos.

## Como rodar

**Jeito mais fácil (Windows):** dê dois cliques em `rodar_apresentacao.bat`. Ele instala o que faltar, gera as figuras e classifica os municípios de exemplo.

**Pelo terminal:**

```bash
pip install numpy pandas matplotlib scipy scikit-learn openpyxl

# Treinar o modelo e gerar todos os arquivos
python projeto_av3_clusterizacao.py

# Consultar o grupo de um município
python projeto_av3_clusterizacao.py --consultar "Londrina"

# Classificar municípios novos
python projeto_av3_clusterizacao.py --classificar DadosExel/novos_municipios_exemplo.xlsx
```

## Estrutura

```
projeto_av3_clusterizacao.py   -> código do projeto
DadosExel/                     -> planilhas do INEP e exemplos
saida/                         -> figuras, CSVs e modelo gerados
saida/LEIA-ME.txt              -> explicação de cada arquivo gerado
```

## Tecnologias

Python, pandas, NumPy, scikit-learn, SciPy e Matplotlib.
