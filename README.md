# ML-recommendation-globo

Análise exploratória e sistema de recomendação de notícias com o dataset
*News Portal User Interactions by Globo.com* (Kaggle).

## Estrutura

```
data/
  articles_metadata.csv         # metadados dos artigos
  articles_embeddings.pickle    # embeddings (NÃO versionado, ver abaixo)
  clicks/clicks/                # cliques por hora (clicks_hour_000.csv ...)
  clicks_sample.csv             # amostra de cliques
exploratory/
  EDA.py                        # análise exploratória dos cliques
  explore.py                    # exploração dos cliques
  explore_artigos.py            # exploração dos artigos e embeddings
```

## Como rodar

### 1. Clonar

```bash
git clone https://github.com/vitorrrfernandes/ML-recommendation-globo.git
cd ML-recommendation-globo
```

### 2. Ambiente Python

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Baixar o arquivo de embeddings

O arquivo `data/articles_embeddings.pickle` (~350 MB) passa do limite de 100 MB
do GitHub e por isso está no `.gitignore`. Baixe o dataset no Kaggle
(*News Portal User Interactions by Globo.com*) e coloque o arquivo em:

```
data/articles_embeddings.pickle
```

Os CSVs de `data/` já vêm no clone, então só o pickle precisa ser baixado.

### 4. Executar os scripts

Rode de dentro da pasta `exploratory/`, pois alguns caminhos são relativos
(`../data/...`):

```bash
cd exploratory
python explore_artigos.py
python explore.py
python EDA.py
```
