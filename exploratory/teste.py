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
# %%
ts_utc = pd.to_datetime(df["click_timestamp"], unit="ms")
ts_br = ts_utc - pd.Timedelta(hours=3)

horas = range(24)
cont_utc = ts_utc.dt.hour.value_counts().reindex(horas, fill_value=0)
cont_br = ts_br.dt.hour.value_counts().reindex(horas, fill_value=0)

# %%
# Validações
assert cont_utc.sum() == cont_br.sum() == len(df)
# Brasília[h] deve ser igual a UTC[(h+3) % 24]  ->  roll de -3 (e não +3)
assert (cont_br.to_numpy() == np.roll(cont_utc.to_numpy(), -3)).all()
# %%
vale_utc, vale_br = cont_utc.idxmin(), cont_br.idxmin()
print(f"vale em UTC: {vale_utc}h | vale em Brasília: {vale_br}h")
print(f"pico em UTC: {cont_utc.idxmax()}h | pico em Brasília: {cont_br.idxmax()}h")
# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)  # mesmo eixo y

for ax, cont, nome in [(axes[0], cont_utc, "UTC"), (axes[1], cont_br, "Brasília (UTC−3)")]:
    cores = ["red" if h == cont.idxmin() else "steelblue" for h in cont.index]
    ax.bar(cont.index, cont.values, color=cores)
    ax.set_title(f"{nome}: vale às {cont.idxmin()}h")
    ax.set_xlabel("Hora do dia")
    ax.set_xticks(range(24))
    ax.tick_params(axis="x", labelsize=8)

axes[0].set_ylabel("Nº de cliques")
fig.suptitle(
    f"O vale de cliques cai às {vale_br}h em Brasília e às {vale_utc}h em UTC: "
    "os timestamps estão em UTC"
)
fig.tight_layout()
plt.show()
# %%
# Hora de criação (created_at_ts): UMA linha por artigo clicado
# df1 é o catálogo inteiro; ficamos só com os artigos que receberam clique.
artigos_clicados = df1[df1["article_id"].isin(df["click_article_id"].unique())]
assert len(artigos_clicados) == df["click_article_id"].nunique()   # 45.542
assert artigos_clicados["article_id"].is_unique                    # sem repetição
print(len(artigos_clicados), "artigos clicados")

ts_ca_utc = pd.to_datetime(artigos_clicados["created_at_ts"], unit="ms")
ts_ca_br = ts_ca_utc - pd.Timedelta(hours=3)

cont_ca_utc = ts_ca_utc.dt.hour.value_counts().reindex(range(24), fill_value=0)
cont_ca_br = ts_ca_br.dt.hour.value_counts().reindex(range(24), fill_value=0)

# %%
# Validações
assert cont_ca_utc.sum() == cont_ca_br.sum() == len(artigos_clicados)
assert (cont_ca_br.to_numpy() == np.roll(cont_ca_utc.to_numpy(), -3)).all()

vale_ca_utc, vale_ca_br = cont_ca_utc.idxmin(), cont_ca_br.idxmin()
print(f"vale em UTC: {vale_ca_utc}h | vale em Brasília: {vale_ca_br}h")
print(f"pico em UTC: {cont_ca_utc.idxmax()}h | pico em Brasília: {cont_ca_br.idxmax()}h")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)

for ax, cont, nome in [(axes[0], cont_ca_utc, "UTC"), (axes[1], cont_ca_br, "Brasília (UTC−3)")]:
    cores = ["red" if h == cont.idxmin() else "steelblue" for h in cont.index]
    ax.bar(cont.index, cont.values, color=cores)
    ax.set_title(f"{nome}: vale às {cont.idxmin()}h")
    ax.set_xlabel("Hora do dia")
    ax.set_xticks(range(24))
    ax.tick_params(axis="x", labelsize=8)

axes[0].set_ylabel("Nº de artigos publicados")
fig.suptitle(
    f"Publicação: vale às {vale_ca_br}h em Brasília e às {vale_ca_utc}h em UTC "
    f"({len(artigos_clicados)} artigos clicados)"
)
fig.tight_layout()
plt.show()
# %%
# TESTE DO HORÁRIO DE VERÃO
# PREVISÃO (escrita antes de rodar): se created_at_ts for o relógio de Brasília
# gravado como se fosse UTC, o degrau da idade fica em ~3,0 h para artigos criados
# ANTES de 15/10/2017 00:00 e em ~2,0 h para os criados DEPOIS (horário de verão,
# UTC-2). Tolerância: ±0,25 h. Se bater nos dois grupos, confirma; se não, a hipótese cai.
# CRITÉRIO DO DEGRAU (fixado antes): histograma de 10 min entre 0 e 24 h; o degrau é o
# início da primeira faixa cuja contagem passa de 10% do pico.

cliques_meta = df.merge(df1[["article_id", "created_at_ts"]],
                        left_on="click_article_id", right_on="article_id", how="left")
assert len(cliques_meta) == len(df)
cliques_meta["idade_h"] = (cliques_meta["click_timestamp"] - cliques_meta["created_at_ts"]) / 3_600_000

# corte no valor BRUTO: 15/10 00:00 tratado como UTC (o relógio local pulou de 00:00 para 01:00)
CORTE = pd.Timestamp("2017-10-15 00:00:00").value // 1_000_000   # ns -> ms
assert CORTE == 1508025600000
cliques_meta["grupo"] = np.where(cliques_meta["created_at_ts"] >= CORTE, "depois", "antes")


def posicao_degrau(idades):
    """Início da primeira faixa de 10 min (0–24 h) com contagem > 10% do pico."""
    bordas = np.arange(0, 24 + 1e-9, 1 / 6)
    contagem, bordas = np.histogram(idades, bins=bordas)
    primeira = np.argmax(contagem > 0.10 * contagem.max())
    return bordas[primeira]


previsto = {"antes": 3.0, "depois": 2.0}
for g in ["antes", "depois"]:
    sub = cliques_meta[cliques_meta["grupo"] == g]
    degrau = posicao_degrau(sub["idade_h"])
    bateu = abs(degrau - previsto[g]) <= 0.25
    print(f"{g:7s} | artigos: {sub['click_article_id'].nunique():6d} | cliques: {len(sub):8d} "
          f"| degrau: {degrau:.2f} h | previsto: {previsto[g]:.1f} h | {'BATEU' if bateu else 'NÃO BATEU'}")

# %%
# Visual: as duas distribuições de idade (0–8 h), normalizadas para comparar a forma
fig, ax = plt.subplots(figsize=(9, 4.5))
for g, cor in [("antes", "steelblue"), ("depois", "darkorange")]:
    idades = cliques_meta.loc[cliques_meta["grupo"] == g, "idade_h"]
    ax.hist(idades[(idades >= 0) & (idades <= 8)], bins=48, density=True,
            histtype="step", lw=2, color=cor, label=f"criados {g} de 15/10")
ax.axvline(3, color="steelblue", ls=":")
ax.axvline(2, color="darkorange", ls=":")
ax.set_xlabel("Idade do artigo no clique (horas)")
ax.set_ylabel("Densidade")
ax.set_title("Degrau da idade antes e depois do horário de verão")
ax.legend()
plt.show()
# %%
