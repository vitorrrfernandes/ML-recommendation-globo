# %% 
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
# %%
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
print(df.shape)   # deve dar (2984586, 5), já com o filtro de data
# %%
cliques_sessao = df.groupby("session_id").size()

print("média:  ", cliques_sessao.mean())
print("mediana:", cliques_sessao.median())
print("p90:    ", cliques_sessao.quantile(0.9))
print("máximo: ", cliques_sessao.max())
# %%
limite = 8

dentro = cliques_sessao[cliques_sessao <= limite]
pct = len(dentro) / len(cliques_sessao) * 100

plt.figure(figsize=(8, 4))
plt.hist(dentro, bins=range(1, limite + 2), align="left", rwidth=0.9)
plt.xticks(range(1, limite + 1))
plt.xlabel("Cliques por sessão")
plt.ylabel("Número de sessões")
plt.title(f"Tamanho das sessões (até {limite} cliques = {pct:.1f}% das sessões)")
plt.show()
# %%
# (b) Concentração de cliques por artigo
cliques_por_artigo = (
    df.groupby("click_article_id").size()
    .sort_values(ascending=False)
    .rename("cliques")
)
n_artigos = len(cliques_por_artigo)         # só artigos com pelo menos 1 clique
total_cliques = cliques_por_artigo.sum()

for frac in (0.01, 0.10):
    k = int(n_artigos * frac)               # arredonda para baixo
    pct_top = cliques_por_artigo.head(k).sum() / total_cliques * 100
    print(f"top {frac:.0%} ({k} artigos de {n_artigos}): {pct_top:.2f}% dos cliques")

# %%
# Artigos com um único clique (a série original não é alterada)
n_artigos_1click = (cliques_por_artigo == 1).sum()
pct_1click = n_artigos_1click / n_artigos * 100
print(f"artigos com 1 clique: {n_artigos_1click} de {n_artigos} = {pct_1click:.1f}%")
# %%
