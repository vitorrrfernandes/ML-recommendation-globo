# %%

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
atual = Path.cwd().resolve()
raiz = next(p for p in [atual, *atual.parents] if (p / "data" / "clicks").is_dir())

arquivos = sorted((raiz / "data" / "clicks").rglob("clicks_hour_*.csv"))
print(raiz)
print(len(arquivos), "arquivos")  # deve dar 385

# %%

colunas = ["user_id", "session_id", "click_article_id", "click_timestamp", "session_start"]

partes = [pd.read_csv(f, usecols=colunas) for f in arquivos]
df = pd.concat([p for p in partes if not p.empty], ignore_index=True)
df = df[df["click_timestamp"] < 1508209200000]
print(df.shape)
# %%
df1 = pd.read_csv('../data/articles_metadata.csv')
df1

# %%
df2 = pd.read_csv('../data/clicks_sample.csv')
df2
# %%
df_inner = pd.merge(df1, df2, left_on="article_id", right_on = 'click_article_id', how="right")

# %%
df_inner
# %%
df_inner['created_at_ts'].isna().sum()

# %%
df_inner['idade_horas'] = (df_inner['click_timestamp'] - df_inner['created_at_ts']) / 3_600_000
# %%
df_inner['idade_horas'].describe()
# %%
(df_inner['idade_horas'] < 0).sum()

# %%
import matplotlib.pyplot as plt

idade = df_inner['idade_horas'].dropna()

mediana = idade.median()
pct_24h = (idade <= 24).mean() * 100
print(f"Mediana: {mediana:.1f} h")
print(f"% de cliques em artigos com idade <= 24h: {pct_24h:.1f}%")

# %%
# Eixo limitado: a cauda vai até ~34.000 h e esmagaria o histograma
limite = 72  # horas (3 dias); ajuste olhando o gráfico
print(f"% de cliques fora do corte (> {limite} h): {(idade > limite).mean() * 100:.1f}%")

fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(idade[(idade >= 0) & (idade <= limite)], bins=72, color="steelblue", edgecolor="white")
ax.axvline(mediana, color="red", linestyle="--", label=f"Mediana = {mediana:.1f} h")
ax.axvline(24, color="orange", linestyle=":", label="24 h")
ax.set_xlabel("Idade do artigo no clique (horas)")
ax.set_ylabel("Nº de cliques")
ax.set_title(f"Distribuição da idade (eixo limitado a {limite} h)")
ax.legend()
plt.show()
# %%
df1
# %%
df2
# %%
# Passo 1: idade de cada clique = clique - criação, em horas
# (df = cliques dos 385 arquivos; df1 = metadados dos artigos)
cliques_meta = df.merge(df1[["article_id", "created_at_ts"]],
                        left_on="click_article_id", right_on="article_id", how="left")
assert len(cliques_meta) == len(df)   # o join não pode duplicar nem perder cliques

# os dois campos estão em ms -> 3.600.000 ms = 1 h
cliques_meta["idade_bruta"] = (
    (cliques_meta["click_timestamp"] - cliques_meta["created_at_ts"]) / 3_600_000
)
print(cliques_meta["idade_bruta"].describe())

df_0to8 = cliques_meta[cliques_meta['idade_bruta'].between(0,8)]
# %%
df_0to8
# %%
