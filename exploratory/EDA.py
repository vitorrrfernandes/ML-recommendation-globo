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
# RESULTADO: antes = 3,00 h (bateu); depois = 2,33 h medido pela função (fora de 2,0 ± 0,25 h).
# RÓTULO: rejeitada pelo critério, com sinal parcial (o grupo "depois" tem mais cliques entre
# 2 e 3 h que o "antes"), causa não explicada.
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
ax.set_title("Degrau medido: 3,00 h antes de 15/10 e 2,33 h depois (previsto 2,0 h): sinal parcial")
ax.legend()
plt.show()

# %%
# (d) Medida opcional: o grupo "depois" é um deslocamento total ou uma mistura?
# Compara a fração dos cliques do "depois" em [2, 3) h com a do "antes" em [3, 4) h.
# PREVISÃO (escrita antes de rodar; NÃO é cega: eu já tinha visto o histograma agregado de
# 0-8 h, onde 3-4 h concentra ~9% dos cliques, e o valor de ~1,9% do "depois" em [2, 3) h):
#   razão = fração(depois em [2,3)) / fração(antes em [3,4)), prevista em ~0,2.
#   Critério fixado antes: razão < 0,5 -> mistura (parte dos artigos segue o relógio local);
#   razão entre 0,8 e 1,2 -> deslocamento total do grupo; entre 0,5 e 0,8 -> inconclusivo.
# Cuidado: o "depois" tem só 1.442 artigos e a janela termina em 17/10, então é amostra pequena.
def fracao_entre(grupo, a, b):
    ida = cliques_meta.loc[cliques_meta["grupo_verao"] == grupo, "idade_bruta"]
    return ida.between(a, b, inclusive="left").mean()


f_dep = fracao_entre("depois", 2, 3)
f_ant = fracao_entre("antes", 3, 4)
f_ant_23 = fracao_entre("antes", 2, 3)
print(f"depois em [2,3) h: {f_dep*100:.2f}% | antes em [3,4) h: {f_ant*100:.2f}% | "
      f"antes em [2,3) h: {f_ant_23*100:.2f}% | razão: {f_dep/f_ant:.2f}")

# %%
# (d) Histograma fino da idade, 0 a 8 h, faixas de 10 min (unidade = clique, não artigo)
# Usa idade_bruta (não idade_horas, que teve as negativas zeradas e criaria uma barra falsa
# na primeira faixa).
df_0a8 = cliques_meta[cliques_meta["idade_bruta"].between(0, 8)]

bordas = np.arange(0, 8 + 1e-9, 1 / 6)   # 49 bordas -> 48 faixas de 10 min
contagem, bordas = np.histogram(df_0a8["idade_bruta"], bins=bordas)
assert len(contagem) == 48
assert contagem.sum() == len(df_0a8)      # nenhum clique se perde na contagem

pct_0a3 = contagem[:18].sum() / contagem.sum() * 100   # 18 faixas de 10 min = 0 a 3 h
print(f"% dos cliques de 0-8 h que caem entre 0 e 3 h: {pct_0a3:.1f}%")

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(bordas[:-1], contagem, width=1 / 6, align="edge",
       color="steelblue", edgecolor="white")
ax.axvline(3, color="red", linestyle="--", label="3 h")
ax.set_xlabel("Idade do artigo no clique (horas, faixas de 10 min)")
ax.set_ylabel("Nº de cliques")
ax.set_title(f"Só {pct_0a3:.1f}% dos cliques de 0-8 h ocorrem antes de 3 h: salto seco em 3,0 h")
ax.set_xticks(range(0, 9))
ax.legend()
plt.show()

# %%
# (d) Cliques por dia, com o dia da semana marcado (dia no relógio de Brasília, UTC-3)
# PREVISÃO (escrita antes de rodar):
#  1. Período: 16 dias completos, de 01/10/2017 (domingo) a 16/10/2017 (segunda), em Brasília.
#     O corte < 1508209200000 é 17/10 00:00 em Brasília, então nenhum dia deve vir pela metade.
#  2. Dias úteis têm mais cliques que fim de semana: razão (média dos úteis / média dos
#     fins de semana) entre 1,1 e 1,5. Confirma se a razão ficar acima de 1,1.
#  3. O feriado de 12/10 (quinta) será o dia útil mais baixo.
#  4. CRITÉRIO DE "QUEBRA DO PADRÃO": dia que difere mais de 25% da média dos OUTROS dias do
#     mesmo tipo (útil ou fim de semana). Prevejo que nenhum dia passe disso.
SIGLAS = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]

dia_br = ts_br.dt.normalize()
cliques_dia = dia_br.value_counts().sort_index()
assert cliques_dia.sum() == len(df)                      # nenhum clique se perde
assert (cliques_dia.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()  # sem buraco

print(f"{len(cliques_dia)} dias: {cliques_dia.index[0]:%d/%m/%Y} ({SIGLAS[cliques_dia.index[0].dayofweek]})"
      f" a {cliques_dia.index[-1]:%d/%m/%Y} ({SIGLAS[cliques_dia.index[-1].dayofweek]})")

fim_semana = cliques_dia.index.dayofweek >= 5
media_util = cliques_dia[~fim_semana].mean()
media_fim = cliques_dia[fim_semana].mean()
razao = media_util / media_fim
print(f"média dia útil: {media_util:,.0f} | média fim de semana: {media_fim:,.0f} | razão: {razao:.2f}")

# desvio de cada dia contra a média dos OUTROS dias do mesmo tipo
desvio = pd.Series(index=cliques_dia.index, dtype=float)
for d in cliques_dia.index:
    mesmo_tipo = fim_semana == (d.dayofweek >= 5)
    outros = cliques_dia[mesmo_tipo & (cliques_dia.index != d)]
    desvio[d] = (cliques_dia[d] / outros.mean() - 1) * 100
for d in cliques_dia.index:
    marca = "  <-- QUEBRA (>25%)" if abs(desvio[d]) > 25 else ""
    print(f"{d:%d/%m} {SIGLAS[d.dayofweek]} | {cliques_dia[d]:8d} cliques | {desvio[d]:+6.1f}% vs mesmo tipo{marca}")

util = cliques_dia[~fim_semana]
print(f"dia útil mais baixo: {util.idxmin():%d/%m} ({util.min()} cliques)")

fig, ax = plt.subplots(figsize=(12, 5))
cores = ["darkorange" if f else "steelblue" for f in fim_semana]
ax.bar(range(len(cliques_dia)), cliques_dia.values, color=cores)
ax.set_xticks(range(len(cliques_dia)))
ax.set_xticklabels([f"{d:%d/%m}\n{SIGLAS[d.dayofweek]}" for d in cliques_dia.index])
ax.set_ylabel("Nº de cliques")
ax.set_title(f"Dias úteis têm {razao:.2f}x os cliques dos fins de semana (dias no relógio de Brasília)")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="steelblue"),
                   plt.Rectangle((0, 0), 1, 1, color="darkorange")],
          labels=["dia útil", "fim de semana"])
plt.show()

# %%
# (e) Usuários recorrentes. Unidade = usuário (user_id).
# PREVISÕES (escritas antes de rodar; NÃO são cegas: o nº de usuários (~300 a 350 mil) veio da
# minha memória do dataset público, não foi medido aqui):
#   P1: % de usuários com 2 ou mais sessões = ~70% (faixa 60% a 80%).
#       Raciocínio: ~1,05 milhão de sessões (2.984.586 / 2,85 do item a) e ~300-350 mil usuários
#       dão ~3 sessões por usuário. A janela de 16 dias puxa o % para baixo (corta quem voltaria).
#   P2: mediana = 2 sessões por usuário e média entre 2,5 e 4 (cauda longa: média > mediana).
#   Critério: P1 acerta se cair em 60%-80%; P2 acerta se mediana = 2 e média em 2,5-4.
#
# RESULTADO: 322.793 usuários e 1.047.822 sessões; média 3,25, mediana 2, p90 7, máximo 207;
#   58,1% com 2+ sessões. P1 errou (58,1% < 60%); P2 acertou.
#
# Só 4 colunas: o df já tem user_id e o corte de 17/10 (carga acima), então não recarrega os CSVs.
colunas_e = ["user_id", "session_id", "session_start", "click_timestamp"]
df_e = df[colunas_e]
assert df_e.shape == (2_984_586, 4)

sessoes = df_e.drop_duplicates(["user_id", "session_id"])   # 1 linha por sessão
assert len(sessoes) == df_e.groupby(["user_id", "session_id"]).ngroups
assert sessoes["session_id"].is_unique       # uma sessão pertence a um único usuário

# nº de sessões DISTINTAS por usuário (contar linhas de cliques daria cliques, não sessões)
sessoes_por_usuario = sessoes.groupby("user_id").size()
assert sessoes_por_usuario.sum() == len(sessoes)
pct_2mais = (sessoes_por_usuario >= 2).mean() * 100

print(f"{len(sessoes_por_usuario):,} usuários | {len(sessoes):,} sessões")
print(f"média: {sessoes_por_usuario.mean():.2f} | mediana: {sessoes_por_usuario.median():.0f} | "
      f"p90: {sessoes_por_usuario.quantile(0.9):.0f} | máximo: {sessoes_por_usuario.max()}")
print(f"% de usuários com 2+ sessões: {pct_2mais:.1f}%")

# %%
# (e) % das sessões de teste cujo usuário já tinha sessão ANTES do início da janela.
# Unidade = sessão de teste. Janelas do plano: 11-12/out e 15-16/out (48 h, Brasília UTC-3).
# PREVISÕES (escritas antes de rodar; mesma ressalva de não serem cegas):
#   P3: janela 1 (10 dias de histórico) = ~55% (faixa 40% a 70%).
#   P4: janela 2 (14 dias de histórico) = ~65% (faixa 50% a 80%).
#   Raciocínio: contar por sessão pesa mais os usuários recorrentes, então o valor fica acima do
#   % medido por usuário. Os dados começam em 01/10, então quem tinha sessão em setembro aparece
#   como novo: o número é um PISO. A janela 2 tem mais histórico, então deve dar mais que a 1.
#   Critério: acerta se cair na faixa; direção certa se janela 2 > janela 1.
#   Decisão ligada: acima de 50% -> usar features de histórico do usuário; abaixo de 30% -> foco
#   em popularidade e recência.
# Regra de "sessão de teste": session_start em [t0, t0 + 48 h). Sessão que começou antes de t0 e
# continua dentro da janela não é de teste, mas CONTA como histórico (o session_start dela é < t0).
# Isso não é vazamento para esta métrica (só pergunta se houve sessão antes de t0). Nas features,
# porém, só valem os cliques com click_timestamp < t0, não a sessão inteira.
#
# RESULTADO: janela 1 = 81,8% (124.950 sessões, 93.022 usuários); janela 2 = 84,7% (102.542
#   sessões, 78.926 usuários). P3 errou, P4 errou (acima da faixa), direção acertou (+2,9 pp).
#   Contar por sessão deu muito mais que por usuário (82-85% contra 58%): quem volta gera a maior
#   parte das sessões. Piso, por causa do início da base em 01/10. Decisão: vale usar histórico.
def pct_sessoes_conhecidas(sessoes, t0, horas=48):
    """% das sessões com session_start em [t0, t0 + horas) cujo usuário tem 1ª sessão antes de t0.
    `sessoes` = 1 linha por sessão, com user_id e session_start (ms). Devolve (pct, n_sessoes, n_usuarios)."""
    primeiro_inicio = sessoes.groupby("user_id")["session_start"].min()
    t1 = t0 + horas * 3_600_000
    teste = sessoes[(sessoes["session_start"] >= t0) & (sessoes["session_start"] < t1)]
    conhecido = teste["user_id"].map(primeiro_inicio) < t0
    return conhecido.mean() * 100, len(teste), teste["user_id"].nunique()


for nome, dia in [("janela 1 (11-12/out)", "2017-10-11"), ("janela 2 (15-16/out)", "2017-10-15")]:
    t0 = int(pd.Timestamp(dia + " 03:00:00", tz="UTC").timestamp() * 1000)   # 00:00 BRT em ms
    pct_conh, n_sess, n_usu = pct_sessoes_conhecidas(sessoes, t0)
    assert n_sess > 0                          # unidade errada em ms daria zero sessões
    print(f"{nome}: {n_sess:,} sessões de teste, {n_usu:,} usuários | "
          f"{pct_conh:.1f}% com usuário já visto antes de t0")

# %%
# (e) Gráfico: sessões de teste com usuário conhecido x cold start, por janela.
# LIGAÇÃO AO PROJETO: 82-85% das sessões de teste são de usuários que o modelo já conhece em t0,
#   então vale construir features de histórico do usuário (decisão: > 50%). Os 15-18% de cold
#   start precisam de um plano B (popularidade e recência), e a avaliação deve medir os dois
#   grupos separados, para a média não esconder um modelo ruim em usuário novo.
janelas = [("Janela 1\n11–12/out", "2017-10-11"), ("Janela 2\n15–16/out", "2017-10-15")]
resultados = []
for nome, dia in janelas:
    t0 = int(pd.Timestamp(dia + " 03:00:00", tz="UTC").timestamp() * 1000)   # 00:00 BRT em ms
    resultados.append((nome, *pct_sessoes_conhecidas(sessoes, t0)))

AZUL, CINZA = "#257de0", "#c9c9c9"
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, (nome, pct, n_sess, _) in enumerate(resultados):
    ax.barh(i, pct, color=AZUL, height=0.55, edgecolor="white", linewidth=2,
            label="Usuário já tinha sessão antes da janela" if i == 0 else None)
    ax.barh(i, 100 - pct, left=pct, color=CINZA, height=0.55, edgecolor="white", linewidth=2,
            label="Usuário novo (cold start)" if i == 0 else None)
    ax.text(pct / 2, i, f"{pct:.1f}%".replace(".", ","), ha="center", va="center",
            color="white", fontsize=12, fontweight="bold")
    ax.text(pct + (100 - pct) / 2, i, f"{100 - pct:.1f}%".replace(".", ","), ha="center", va="center",
            color="#191919", fontsize=11)
    ax.text(101, i, f"{n_sess:,} sessões".replace(",", "."), va="center", color="#666666",
            fontsize=9)

ax.set_yticks(range(len(resultados)), [r[0] for r in resultados])
ax.invert_yaxis()                             # janela 1 em cima
ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], color="#666666")
ax.set_xlabel("% das sessões de teste (início às 00:00 de Brasília = 03:00 UTC, 48 h)",
              color="#666666")
for lado in ["top", "right", "left"]:
    ax.spines[lado].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_title("82–85% das sessões de teste são de usuários já conhecidos:\n"
             "vale usar o histórico do usuário", loc="left", fontsize=13)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=2, frameon=False)
ax.text(0, -0.52, "É um piso: a base começa em 01/10, então quem leu em setembro aparece "
        "como novo. Por usuário (e não por sessão), só 58,1% têm 2+ sessões.",
        transform=ax.transAxes, fontsize=8, color="#666666")
plt.tight_layout()
plt.show()


# %%
