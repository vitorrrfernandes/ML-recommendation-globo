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
bordas = np.arange(0, 8 + 1e-9, 1/6)   # 49 bordas -> 48 faixas
contagem, bordas = np.histogram(df_0to8["idade_bruta"], bins=bordas)
# %%
print(len(contagem), "faixas")          # deve dar 48
print(contagem.sum(), "=", len(df_0to8))  # as duas contas devem bater
print(contagem)
# %%
pct_0a3 = contagem[:18].sum() / contagem.sum() * 100   # 18 faixas de 10 min = 0 a 3 h
print(f"% dos cliques de 0-8 h que caem entre 0 e 3 h: {pct_0a3:.1f}%")

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(bordas[:-1], contagem, width=1/6, align="edge",
       color="steelblue", edgecolor="white")
ax.axvline(3, color="red", linestyle="--", label="3 h")
ax.set_xlabel("Idade do artigo no clique (horas, faixas de 10 min)")
ax.set_ylabel("Nº de cliques")
ax.set_title(f"Só {pct_0a3:.1f}% dos cliques de 0-8 h ocorrem antes de 3 h: salto seco em 3,0 h")
ax.set_xticks(range(0, 9))
ax.legend()
plt.show()

# %%

df1

# %%
teste = pd.to_datetime(df2['click_timestamp'], unit = 'ms') - pd.Timedelta(hours=3)
teste2 = pd.to_datetime(df2['click_timestamp']).dt.date.value_counts().sort_index()
teste2
# %%
df1
# %%
contagem_sessoes_cliente = df2.groupby('user_id')['session_id'].value_counts().reset_index()
qtd_sessoes_cliente = df2['user_id'].sum()
qtd_sessoes_cliente
# %%
contagem_sessoes_cliente_m2 = contagem_sessoes_cliente[contagem_sessoes_cliente['count'] >= 2 ]
pct_usuario_m2_sessoes = contagem_sessoes_cliente_m2['count'].value_counts() / (qtd_sessoes_cliente)
pct_usuario_m2_sessoes * 100
# %%
# Item (e): recarrega os cliques só com as colunas necessárias (inclui user_id).
# Atenção: isto SUBSTITUI o df (sem click_article_id). Para rodar as células do histograma
# de novo, execute antes a célula de carga lá de cima.
colunas_e = ["user_id", "session_id", "session_start", "click_timestamp"]
partes = [pd.read_csv(f, usecols=colunas_e) for f in arquivos]
df = pd.concat([p for p in partes if not p.empty], ignore_index=True)   # ignora arquivos vazios
df = df[df["click_timestamp"] < 1508209200000]    # corte de 17/10 (00:00 BRT = 03:00 UTC)
print(df.shape)                                   # deve dar (2984586, 4)
assert len(df) == 2_984_586
# %%
# Item (e): usuários recorrentes. Unidade = usuário (user_id), base = df (385 arquivos).
#
# PREVISÕES (escritas ANTES de rodar):
# P1: % de usuários com 2 ou mais sessões = ~70% (faixa 60% a 80%).
#     Raciocínio: item (a) deu média de 2,85 cliques/sessão -> ~1,05 milhão de sessões
#     (2.984.586 / 2,85). Se houver ~300 a 350 mil usuários, dá ~3 sessões por usuário.
#     Com cauda longa a média passa da mediana, então a maioria não precisa ter 2+,
#     mas a média acima de 2 sugere que a maior parte volta.
#     Limitação do palpite: o número de usuários veio da minha memória do dataset
#     público, não foi medido aqui.
#     Janela de só 16 dias corta quem voltaria depois e puxa o % para baixo.
# P2: mediana de sessões por usuário = 2 (média ~3, acima da mediana pela cauda longa).
# Critério: P1 acerta se o valor cair na faixa 60% a 80%. P2 acerta se a mediana for
#     exatamente 2 e a média ficar entre 2,5 e 4. Fora disso, a hipótese de "maioria
#     recorrente" estava errada e registro o motivo sem reescrever a previsão.

sessoes_por_usuario = df.groupby("user_id")["session_id"].nunique()
n_usuarios = len(sessoes_por_usuario)
print(n_usuarios, "usuários;", df["session_id"].nunique(), "sessões")
assert sessoes_por_usuario.sum() == df.groupby(["user_id", "session_id"]).ngroups

pct_2mais = (sessoes_por_usuario >= 2).mean() * 100
print(f"% de usuários com 2+ sessões: {pct_2mais:.1f}%")
print(f"Mediana: {sessoes_por_usuario.median():.0f} | média: {sessoes_por_usuario.mean():.2f} | "
      f"p90: {sessoes_por_usuario.quantile(0.9):.0f} | máx: {sessoes_por_usuario.max()}")
# %%
# Item (e): sessões por usuário. Previsões P1 e P2 já escritas acima, antes de rodar.
# Passo 1: nº de sessões DISTINTAS por usuário (nunique), reaproveitando sessoes_por_usuario.
# Passo 2: estatísticas sobre essa série (uma linha por usuário).
media_sess = sessoes_por_usuario.mean()
mediana_sess = sessoes_por_usuario.median()
p90_sess = sessoes_por_usuario.quantile(0.9)
max_sess = sessoes_por_usuario.max()
# pct_2mais já foi calculado na célula anterior (reaproveitado, não recalculado)

print(f"Média: {media_sess:.2f} | mediana: {mediana_sess:.0f} | p90: {p90_sess:.0f} | máx: {max_sess}")
print(f"% de usuários com 2+ sessões: {pct_2mais:.1f}%")
print(f"P1 (60 a 80%): {'acertou' if 60 <= pct_2mais <= 80 else 'errou'} | "
      f"P2 (mediana 2 e média 2,5 a 4): "
      f"{'acertou' if mediana_sess == 2 and 2.5 <= media_sess <= 4 else 'errou'}")
# %%
# Item (e), parte 2: % das sessões de teste cujo usuário já tinha sessão ANTES da janela.
# Unidade = sessão de teste (não usuário). Janelas do plano: 11-12/out e 15-16/out,
# 48 h cada, em Brasília (UTC-3) -> 00:00 BRT = 03:00 UTC.
#
# PREVISÕES (escritas ANTES de rodar):
# P3: janela 1 (11-12/out, 10 dias de histórico) = ~55% (faixa 40% a 70%).
# P4: janela 2 (15-16/out, 14 dias de histórico) = ~65% (faixa 50% a 80%).
#     Raciocínio: contar por sessão pesa mais os usuários recorrentes, então o valor
#     fica acima do "% de usuários com 2+ sessões" medido em usuários. Os dados começam
#     em 01/10: quem tinha sessão em setembro aparece como novo, então o número é um
#     PISO do real. A janela 2 tem mais histórico, então deve dar mais que a janela 1.
# Critério: acerto se cair na faixa; direção certa se janela 2 > janela 1.
# Decisão ligada ao resultado: acima de 50% -> vale usar features de histórico do usuário
#     (cold start é minoria); abaixo de 30% -> foco em popularidade e recência.
# Regra de "sessão de teste": session_start dentro de [t0, t0 + 48 h). Sessão que começou
#     antes de t0 e continua dentro da janela NÃO é de teste (e não conta como histórico).

sessoes = df.drop_duplicates(["user_id", "session_id"])   # 1 linha por sessão
assert len(sessoes) == df.groupby(["user_id", "session_id"]).ngroups
primeiro_inicio = sessoes.groupby("user_id")["session_start"].min()   # 1ª sessão de cada usuário

for nome, dia in [("janela 1 (11-12/out)", "2017-10-11"), ("janela 2 (15-16/out)", "2017-10-15")]:
    t0 = int(pd.Timestamp(dia + " 03:00:00", tz="UTC").timestamp() * 1000)   # 00:00 BRT em ms
    t1 = t0 + 48 * 3_600_000
    teste_s = sessoes[(sessoes["session_start"] >= t0) & (sessoes["session_start"] < t1)]
    ja_conhecido = teste_s["user_id"].map(primeiro_inicio) < t0   # 1º início do usuário < t0
    print(f"{nome}: {len(teste_s):,} sessões de teste, {teste_s['user_id'].nunique():,} usuários")
    print(f"  % de sessões de teste com usuário já visto antes de t0: {ja_conhecido.mean() * 100:.1f}%")
# %%
