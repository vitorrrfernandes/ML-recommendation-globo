# %% 
import numpy as np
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
# Gráfico: curva de concentração (escolhida em vez do ranking log-log).
# Justificativa: a pergunta é "quanto dos cliques fica com poucos artigos", e a
# curva responde isso diretamente (x = % de artigos do mais ao menos clicado,
# y = % acumulado de cliques), com a diagonal como referência de distribuição
# uniforme. O ranking log-log mostra a cauda longa, mas esconde a % acumulada.
# Eixo x em escala log: o topo (1%, 10%) fica visível em vez de colado no eixo.
pct_artigos = (np.arange(1, n_artigos + 1) / n_artigos) * 100
pct_cliques = cliques_por_artigo.cumsum().to_numpy() / total_cliques * 100

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(pct_artigos, pct_cliques, lw=2, label="Observado")
ax.plot(pct_artigos, pct_artigos, "--", color="gray", label="Distribuição uniforme")
ax.set_xscale("log")

for frac in (0.01, 0.10):
    k = int(n_artigos * frac)
    x, y = frac * 100, pct_cliques[k - 1]
    ax.scatter([x], [y], color="red", zorder=3)
    ax.annotate(f"top {frac:.0%}: {y:.1f}% dos cliques", (x, y),
                textcoords="offset points", xytext=(8, -14))

ax.set_xlabel("% de artigos (do mais ao menos clicado, escala log)")
ax.set_ylabel("% acumulado de cliques")
ax.set_title("Concentração de cliques por artigo")
ax.set_ylim(0, 100)
ax.grid(alpha=0.3, which="both")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
# %%

# (c) Idade do artigo no clique
meta = pd.read_csv(raiz / "data" / "articles_metadata.csv",
                   usecols=["article_id", "created_at_ts"])

cliques_meta = df.merge(meta, left_on="click_article_id", right_on="article_id", how="left")
assert len(cliques_meta) == len(df)   # o join não pode duplicar nem perder cliques
print("cliques sem created_at_ts:", cliques_meta["created_at_ts"].isna().sum())

# ambos os timestamps estão em ms -> 3.600.000 ms = 1 h
cliques_meta["idade_horas"] = (
    (cliques_meta["click_timestamp"] - cliques_meta["created_at_ts"]) / 3_600_000
)
print(cliques_meta["idade_horas"].describe())

# %%
# Idades negativas (clique antes da criação registrada)
negativas = cliques_meta["idade_horas"] < 0
n_neg = int(negativas.sum())
pct_neg = n_neg / len(cliques_meta) * 100
print(f"idades negativas: {n_neg} de {len(cliques_meta)} = {pct_neg:.3f}%")
print(f"negativas abaixo de -24h: {int((cliques_meta['idade_horas'] < -24).sum())}")

# DECISÃO: zerar (idade = 0), mantendo o clique e sinalizando em `idade_negativa`.
# Justificativa: o clique é real; o erro está no created_at_ts registrado (o
# artigo já estava no ar). Descartar mudaria o nº de cliques e quebraria a
# contagem dos itens (a) e (b); com 0,12% o efeito nas estatísticas é desprezível.
cliques_meta["idade_negativa"] = negativas
cliques_meta["idade_horas"] = cliques_meta["idade_horas"].clip(lower=0)

# %%
idade = cliques_meta["idade_horas"]
mediana = idade.median()
pct_24h = (idade <= 24).mean() * 100
limite = 72  # horas (3 dias): a cauda chega a ~34.000 h e esmagaria o histograma
pct_fora = (idade > limite).mean() * 100

print(f"mediana: {mediana:.1f} h")
print(f"% dos cliques em artigos com <= 24h: {pct_24h:.1f}%")
print(f"% dos cliques fora do corte (> {limite} h): {pct_fora:.1f}%")

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.hist(idade[idade <= limite], bins=limite, color="steelblue", edgecolor="white")
ax.axvline(mediana, color="red", linestyle="--", label=f"Mediana = {mediana:.1f} h")
ax.axvline(24, color="orange", linestyle=":", label="24 h")
ax.set_xlabel(f"Idade do artigo no clique (horas; eixo limitado a {limite} h, {pct_fora:.1f}% dos cliques ficam fora)")
ax.set_ylabel("Nº de cliques")
ax.set_title(f"{pct_24h:.0f}% dos cliques são em artigos de até 24h")
ax.legend()
fig.text(0.5, 0.01,
         "Quase todo o consumo é de conteúdo recém-publicado: o recomendador precisa\n"
         "lidar com artigos novos (cold start) e dar peso à recência.",
         ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1))
plt.show()
# %%
