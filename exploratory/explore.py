# %% 

import pandas as pd
from pathlib import Path
# %%

# Sobe as pastas a partir do diretório atual até achar data/clicks
atual = Path.cwd().resolve()
raiz = next(p for p in [atual, *atual.parents] if (p / "data" / "clicks").is_dir())

arquivos = sorted((raiz / "data" / "clicks").rglob("clicks_hour_*.csv"))
print(raiz)
print(len(arquivos), "arquivos")  # deve dar 385

# %%

colunas = ["session_id", "click_article_id", "click_timestamp", "session_start"]

partes = [pd.read_csv(f, usecols=colunas) for f in arquivos]
df = pd.concat([p for p in partes if not p.empty], ignore_index=True)
print(df.shape)   # deve dar (2988181, 4)

# %%
corte = pd.Timestamp("2017-10-17 03:00", tz="UTC")
corte_ms = int(corte.timestamp() * 1000)   # 1508209200000
df = df[df["click_timestamp"] < corte_ms]
# %%
print("sessões:", df["session_id"].nunique())
# %%
print(len(df), "linhas")
# %%
print(df.dtypes)
# %%
