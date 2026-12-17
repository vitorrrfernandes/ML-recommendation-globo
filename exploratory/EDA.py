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
# (d) Hora do dia dos cliques, em UTC e em Brasília (UTC-3, deslocamento fixo)
ts_utc = pd.to_datetime(df["click_timestamp"], unit="ms")
ts_br = ts_utc - pd.Timedelta(hours=3)

cont_utc = ts_utc.dt.hour.value_counts().reindex(range(24), fill_value=0)
cont_br = ts_br.dt.hour.value_counts().reindex(range(24), fill_value=0)

# Validações: soma bate e Brasília[h] == UTC[(h+3) % 24]  ->  roll de -3
assert cont_utc.sum() == cont_br.sum() == len(df)
assert (cont_br.to_numpy() == np.roll(cont_utc.to_numpy(), -3)).all()

vale_utc, vale_br = cont_utc.idxmin(), cont_br.idxmin()
print(f"cliques | vale em UTC: {vale_utc}h | vale em Brasília: {vale_br}h")
print(f"cliques | pico em UTC: {cont_utc.idxmax()}h | pico em Brasília: {cont_br.idxmax()}h")


def barras_dois_relogios(cont_utc, cont_br, ylabel, titulo):
    """Dois painéis (UTC e Brasília) com o mesmo eixo y; o vale em vermelho."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, cont, nome in [(axes[0], cont_utc, "UTC"), (axes[1], cont_br, "Brasília (UTC−3)")]:
        cores = ["red" if h == cont.idxmin() else "steelblue" for h in cont.index]
        ax.bar(cont.index, cont.values, color=cores)
        ax.set_title(f"{nome}: vale às {cont.idxmin()}h")
        ax.set_xlabel("Hora do dia")
        ax.set_xticks(range(24))
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(titulo)
    fig.tight_layout()
    plt.show()


barras_dois_relogios(
    cont_utc, cont_br, "Nº de cliques",
    f"O vale de cliques cai às {vale_br}h em Brasília e às {vale_utc}h em UTC: "
    "os timestamps dos cliques estão em UTC",
)

# %%
# (d) Hora do dia de created_at_ts: UMA linha por artigo clicado, nos dois relógios.
# Vale só como INDÍCIO: hora de publicação e hora de leitura são comportamentos
# diferentes e podem estar defasadas por motivos reais.
artigos_clicados = meta[meta["article_id"].isin(df["click_article_id"].unique())]
assert len(artigos_clicados) == df["click_article_id"].nunique()   # 45.542
assert artigos_clicados["article_id"].is_unique                    # sem repetição

ts_ca_utc = pd.to_datetime(artigos_clicados["created_at_ts"], unit="ms")
ts_ca_br = ts_ca_utc - pd.Timedelta(hours=3)

cont_ca_utc = ts_ca_utc.dt.hour.value_counts().reindex(range(24), fill_value=0)
cont_ca_br = ts_ca_br.dt.hour.value_counts().reindex(range(24), fill_value=0)

assert cont_ca_utc.sum() == cont_ca_br.sum() == len(artigos_clicados)
assert (cont_ca_br.to_numpy() == np.roll(cont_ca_utc.to_numpy(), -3)).all()

vale_ca_utc, vale_ca_br = cont_ca_utc.idxmin(), cont_ca_br.idxmin()
print(f"criação | vale em UTC: {vale_ca_utc}h | vale em Brasília: {vale_ca_br}h")
print(f"criação | pico em UTC: {cont_ca_utc.idxmax()}h | pico em Brasília: {cont_ca_br.idxmax()}h")

barras_dois_relogios(
    cont_ca_utc, cont_ca_br, "Nº de artigos publicados",
    f"Publicação: vale às {vale_ca_br}h em Brasília e às {vale_ca_utc}h em UTC "
    f"({len(artigos_clicados)} artigos clicados)",
)

# %%
# INVESTIGAÇÃO: degrau seco em 3,0 h na idade do artigo (item c)
# Hipótese: created_at_ts seria o relógio de Brasília gravado como se fosse UTC.
# PREVISÃO (escrita antes de rodar): degrau em ~3,0 h para artigos criados ANTES de
# 15/10/2017 00:00 e em ~2,0 h para os criados DEPOIS (horário de verão, UTC-2).
# Tolerância: ±0,25 h. Se bater nos dois grupos, confirma; se não, a hipótese cai.
# CRITÉRIO DO DEGRAU (fixado antes): histograma de 10 min entre 0 e 24 h; o degrau é
# o início da primeira faixa cuja contagem passa de 10% do pico.
#
# RESULTADO: antes = 3,00 h (bateu); depois = 2,33 h (não bateu), e o degrau principal
# continua em 3 h no gráfico. Hipótese rejeitada.
# DECISÃO: manter created_at_ts sem correção. Anomalia investigada, não explicada.

# idade BRUTA: o item (c) zerou as negativas, o teste precisa da medida original
cliques_meta["idade_bruta"] = (
    (cliques_meta["click_timestamp"] - cliques_meta["created_at_ts"]) / 3_600_000
)

# corte no valor BRUTO: 15/10 00:00 tratado como UTC (o relógio local pulou de 00:00 para 01:00)
CORTE = pd.Timestamp("2017-10-15 00:00:00").value // 1_000_000   # ns -> ms
assert CORTE == 1508025600000
cliques_meta["grupo_verao"] = np.where(cliques_meta["created_at_ts"] >= CORTE, "depois", "antes")


def posicao_degrau(idades):
    """Início da primeira faixa de 10 min (0–24 h) com contagem > 10% do pico."""
    bordas = np.arange(0, 24 + 1e-9, 1 / 6)
    contagem, bordas = np.histogram(idades, bins=bordas)
    primeira = np.argmax(contagem > 0.10 * contagem.max())
    return bordas[primeira]


previsto = {"antes": 3.0, "depois": 2.0}
for g in ["antes", "depois"]:
    sub = cliques_meta[cliques_meta["grupo_verao"] == g]
    degrau = posicao_degrau(sub["idade_bruta"])
    bateu = abs(degrau - previsto[g]) <= 0.25
    print(f"{g:7s} | artigos: {sub['click_article_id'].nunique():6d} | cliques: {len(sub):8d} "
          f"| degrau: {degrau:.2f} h | previsto: {previsto[g]:.1f} h | {'BATEU' if bateu else 'NÃO BATEU'}")

# %%
# Visual da investigação: as duas distribuições de idade (0–8 h), normalizadas
fig, ax = plt.subplots(figsize=(9, 4.5))
for g, cor in [("antes", "steelblue"), ("depois", "darkorange")]:
    idades_g = cliques_meta.loc[cliques_meta["grupo_verao"] == g, "idade_bruta"]
    ax.hist(idades_g[(idades_g >= 0) & (idades_g <= 8)], bins=48, density=True,
            histtype="step", lw=2, color=cor, label=f"criados {g} de 15/10")
ax.axvline(3, color="steelblue", ls=":")
ax.axvline(2, color="darkorange", ls=":")
ax.set_xlabel("Idade do artigo no clique (horas)")
ax.set_ylabel("Densidade")
ax.set_title("O degrau fica em 3 h antes e depois do horário de verão")
ax.legend()
plt.show()
# %%

