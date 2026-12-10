"""
Teste de viabilidade - recomendacao de noticias (Globo.com G1)

CRITERIOS FIXADOS ANTES DE RODAR
Tarefa: prever o proximo clique de uma sessao dado o que ja foi clicado (candidatos = artigos publicados nas ultimas 48h
antes do inicio da hora do clique; artigos ja vistos na sessao sao excluidos).
Janelas de teste: 11-12/out e 15-16/out de 2017 (treino/estatisticas apenas com dados anteriores).
Baselines: aleatorio no pool, popular global, populares na ultima 1h/3h/24h, mais novos.
Modelo: hibrido (popularidade recente + frescor + similaridade por embedding + transicoes item->item),
pesos escolhidos por busca aleatoria na VALIDACAO (dia anterior ao teste), nunca no teste.
  CONTINUAR se, pooled nas duas janelas:
    (a) teto de recall do pool >= 80% (candidatos cobrem o alvo);
    (b) HR@10 do hibrido - HR@10 do MELHOR baseline >= +2,0 pp, com limite inferior do IC95% (bootstrap por sessao) > 0,
        e diferenca positiva nas duas janelas;
    (c) MRR@10 do hibrido >= MRR@10 do melhor baseline.
  Caso contrario: NAO CONTINUAR como projeto de recomendador (vira relatorio curto).
Empates nos scores sao tratados por esperanca sob desempate aleatorio.
"""
import sys
import io
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(sys.argv[1])
rng = np.random.default_rng(11)
H_MS = 3_600_000
T_START = int(pd.Timestamp("2017-10-01 03:00").value // 1_000_000)
T_END = int(pd.Timestamp("2017-10-17 03:00").value // 1_000_000)
POOL_H = 48
N_SESS_TEST = 12000
N_SESS_VAL = 5000
WINDOWS = [pd.Timestamp("2017-10-11 03:00"), pd.Timestamp("2017-10-15 03:00")]
FEATS = ["pop1", "pop3", "pop24", "fresh", "sim", "trans"]


# ---------------- carga ----------------
files = sorted((BASE / "clicks" / "clicks").glob("clicks_hour_*.csv"))
_frames = [pd.read_csv(f, usecols=["user_id", "session_id", "session_start", "click_article_id", "click_timestamp"])
           for f in files]
df = pd.concat([x for x in _frames if len(x) > 0], ignore_index=True)  # ignora horas sem cliques (arquivo so com cabecalho)
df = df[(df["click_timestamp"] < T_END) & (df["session_start"] >= T_START - H_MS) & (df["session_start"] < T_END)]
df = df.sort_values(["session_id", "click_timestamp"], kind="stable").reset_index(drop=True)
sz = df.groupby("session_id")["click_article_id"].transform("size")
df = df[sz >= 2].reset_index(drop=True)
df["click_article_id"] = df["click_article_id"].astype(np.int64)
print(f"Cliques apos limpeza: {len(df):,} | sessoes: {df['session_id'].nunique():,}")

meta = pd.read_csv(BASE / "articles_metadata.csv")
assert (meta["article_id"].values == np.arange(len(meta))).all()
created = meta["created_at_ts"].values.astype(np.int64)
N_ART = len(meta)


class SafeUnpickler(pickle.Unpickler):
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
               ("numpy._core.multiarray", "scalar"), ("numpy.core.numeric", "_frombuffer"),
               ("numpy._core.numeric", "_frombuffer")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"global bloqueado: {module}.{name}")


with open(BASE / "articles_embeddings.pickle", "rb") as fh:
    E = SafeUnpickler(fh).load()
E = np.asarray(E, dtype=np.float32)
assert E.shape[0] == N_ART, E.shape
E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
print("Embeddings:", E.shape)

# ---------------- contagens por hora ----------------
uniq = np.unique(df["click_article_id"].values)
colmap = np.full(N_ART, -1, dtype=np.int64)
colmap[uniq] = np.arange(len(uniq))
n_hours = (T_END - T_START) // H_MS + 1
hidx = np.clip((df["click_timestamp"].values - T_START) // H_MS, 0, n_hours - 1)
Hc = np.zeros((n_hours, len(uniq)), dtype=np.int32)
np.add.at(Hc, (hidx, colmap[df["click_article_id"].values]), 1)
cum = np.vstack([np.zeros((1, len(uniq)), np.int32), np.cumsum(Hc, axis=0)])  # cum[h] = cliques em horas < h

order = np.argsort(created, kind="stable")
sorted_created = created[order]


def pool_for_hour(h):
    hs = T_START + h * H_MS
    lo = np.searchsorted(sorted_created, hs - POOL_H * H_MS, side="right")
    hi = np.searchsorted(sorted_created, hs, side="right")
    return order[lo:hi], hs


def pop_window(h, w, ids):
    cols = colmap[ids]
    v = np.zeros(len(ids), dtype=np.float32)
    ok = cols >= 0
    v[ok] = (cum[h] - cum[max(0, h - w)])[cols[ok]]
    return v


def pop_upto(hcut, ids):
    cols = colmap[ids]
    v = np.zeros(len(ids), dtype=np.float32)
    ok = cols >= 0
    v[ok] = cum[hcut][cols[ok]]
    return v


def build_samples(start_ms, end_ms, n_sess):
    s = df[(df["session_start"] >= start_ms) & (df["session_start"] < end_ms)]
    sess = s["session_id"].unique()
    if len(sess) > n_sess:
        sess = rng.choice(sess, n_sess, replace=False)
    s = s[s["session_id"].isin(sess)].copy()
    g = s.groupby("session_id")
    s["pos"] = g.cumcount()
    for j in range(1, 6):
        s[f"p{j}"] = g["click_article_id"].shift(j)
    s["tprev"] = g["click_timestamp"].shift(1)
    s = s[s["pos"] >= 1].copy()
    s = s[s["tprev"] < T_END]
    s["h"] = np.clip((s["tprev"].values - T_START) // H_MS, 0, n_hours - 1).astype(int)
    return s.reset_index(drop=True)


def build_trans(cut_ms):
    d = df[df["click_timestamp"] < cut_ms]
    g = d.groupby("session_id")
    a = d["click_article_id"].values
    b = g["click_article_id"].shift(-1).values
    ok = ~np.isnan(b)
    pairs = pd.DataFrame({"a": a[ok], "b": b[ok].astype(np.int64)}).groupby(["a", "b"]).size().reset_index(name="c")
    trans = {}
    for a_id, grp in pairs.groupby("a"):
        trans[a_id] = (grp["b"].values, grp["c"].values.astype(np.float32))
    return trans


HARM = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, 11))])


def eval_scores(S, tpos):
    """S: (n,m) scores; tpos: (n,) posicao do alvo no pool (-1 se fora). Retorna hr5, hr10, mrr10 esperados com empates aleatorios."""
    n = S.shape[0]
    hr5 = np.zeros(n); hr10 = np.zeros(n); mrr = np.zeros(n)
    ok = tpos >= 0
    if ok.any():
        Sk = S[ok]
        t = Sk[np.arange(Sk.shape[0]), tpos[ok]]
        gt = (Sk > t[:, None]).sum(1)
        eq = (Sk == t[:, None]).sum(1)
        hr5[ok] = np.clip((5 - gt) / eq, 0, 1)
        hr10[ok] = np.clip((10 - gt) / eq, 0, 1)
        hi = np.minimum(gt + eq, 10)
        lo = np.minimum(gt, 10)
        mrr[ok] = (HARM[hi] - HARM[lo]) / eq
    return hr5, hr10, mrr


def make_features(samp_h, h, trans, hcut):
    P, hs = pool_for_hour(h)
    m = len(P)
    if m == 0:
        return None
    posmap = np.full(N_ART, -1, dtype=np.int64)
    posmap[P] = np.arange(m)
    pop1 = pop_window(h, 1, P); pop3 = pop_window(h, 3, P); pop24 = pop_window(h, 24, P)
    popg = pop_upto(hcut, P)
    age = (hs - created[P]) / H_MS
    fresh = np.exp(-age / 12.0).astype(np.float32)
    n = len(samp_h)
    # contexto: media dos embeddings dos ultimos 3 itens
    ctx = np.zeros((n, E.shape[1]), dtype=np.float32)
    for j in (1, 2, 3):
        col = samp_h[f"p{j}"].values
        okc = ~np.isnan(col)
        ctx[okc] += E[col[okc].astype(np.int64)]
    ctx /= (np.linalg.norm(ctx, axis=1, keepdims=True) + 1e-9)
    sim = (ctx @ E[P].T + 1.0) / 2.0
    tr = np.zeros((n, m), dtype=np.float32)
    last = samp_h["p1"].values.astype(np.int64)
    for i, a in enumerate(last):
        v = trans.get(a)
        if v is not None:
            pp = posmap[v[0]]
            mk = pp >= 0
            tr[i, pp[mk]] = v[1][mk]
    seen = np.zeros((n, m), dtype=bool)
    for j in range(1, 6):
        col = samp_h[f"p{j}"].values
        okc = ~np.isnan(col)
        pp = np.full(n, -1)
        pp[okc] = posmap[col[okc].astype(np.int64)]
        r = np.where(pp >= 0)[0]
        seen[r, pp[r]] = True
    tpos = posmap[samp_h["click_article_id"].values.astype(np.int64)]
    lg = lambda x: np.log1p(x) / (np.log1p(x.max()) + 1e-9) if x.max() > 0 else x * 0
    F = {
        "pop1": np.broadcast_to(lg(pop1), (n, m)), "pop3": np.broadcast_to(lg(pop3), (n, m)),
        "pop24": np.broadcast_to(lg(pop24), (n, m)), "popg": np.broadcast_to(popg, (n, m)),
        "fresh": np.broadcast_to(fresh, (n, m)), "sim": sim,
        "trans": np.minimum(1.0, np.log1p(tr) / np.log(21.0)),
    }
    return F, seen, tpos, m


def apply_seen(S, seen):
    S = S.astype(np.float32, copy=True)
    S[seen] = -np.inf
    return S


rand_w = [np.array(w) for w in
          [rng.choice([0, 0.25, 0.5, 1, 2, 4], size=len(FEATS)) for _ in range(80)] if w.sum() > 0]
rand_w += [np.eye(len(FEATS))[i] for i in range(len(FEATS))]


def choose_weights(val_start):
    s = build_samples(val_start - 24 * H_MS, val_start, N_SESS_VAL)
    trans = build_trans(val_start - 24 * H_MS)
    hcut = int((val_start - 24 * H_MS - T_START) // H_MS)
    score = np.zeros(len(rand_w)); cnt = 0
    for h, grp in s.groupby("h"):
        r = make_features(grp.reset_index(drop=True), h, trans, hcut)
        if r is None:
            continue
        F, seen, tpos, m = r
        Fs = np.stack([F[k] for k in FEATS], axis=-1)
        for wi, w in enumerate(rand_w):
            sc = apply_seen(Fs @ w.astype(np.float32), seen)
            score[wi] += eval_scores(sc, tpos)[1].sum()
        cnt += len(grp)
    best = int(np.argmax(score))
    print(f"  validacao: {cnt} amostras | melhor HR@10 val = {score[best]/cnt:.3f} | pesos {dict(zip(FEATS, rand_w[best]))}")
    return rand_w[best]


METHODS = ["aleatorio", "pop_global", "pop1h", "pop3h", "pop24h", "mais_novos", "conteudo", "transicao", "hibrido"]
res = []  # linhas por amostra
for wi_, t0 in enumerate(WINDOWS):
    t0ms = int(t0.value // 1_000_000)
    t1ms = t0ms + 48 * H_MS
    print(f"\nJanela {wi_+1}: teste {t0} -> {t0 + pd.Timedelta(hours=48)}")
    w = choose_weights(t0ms)
    s = build_samples(t0ms, t1ms, N_SESS_TEST)
    trans = build_trans(t0ms)
    hcut = int((t0ms - T_START) // H_MS)
    print(f"  amostras de teste: {len(s):,} | sessoes: {s['session_id'].nunique():,}")
    for h, grp in s.groupby("h"):
        grp = grp.reset_index(drop=True)
        r = make_features(grp, h, trans, hcut)
        if r is None:
            continue
        F, seen, tpos, m = r
        Fs = np.stack([F[k] for k in FEATS], axis=-1)
        scs = {
            "aleatorio": np.zeros((len(grp), m), np.float32),
            "pop_global": F["popg"], "pop1h": F["pop1"], "pop3h": F["pop3"], "pop24h": F["pop24"],
            "mais_novos": F["fresh"], "conteudo": F["sim"], "transicao": F["trans"],
            "hibrido": Fs @ w.astype(np.float32),
        }
        out = {"session_id": grp["session_id"].values, "janela": wi_ + 1, "pos": grp["pos"].values,
               "no_pool": (tpos < 0), "pool": m}
        for name, sc in scs.items():
            hr5, hr10, mrr = eval_scores(apply_seen(sc, seen), tpos)
            out[f"{name}_hr5"] = hr5; out[f"{name}_hr10"] = hr10; out[f"{name}_mrr"] = mrr
        res.append(pd.DataFrame(out))

R = pd.concat(res, ignore_index=True)
print(f"\nAmostras avaliadas: {len(R):,} | sessoes: {R['session_id'].nunique():,} | tamanho medio do pool: {R['pool'].mean():.0f}")
recall = 1 - R["no_pool"].mean()
print(f"Teto de recall do pool (alvo esta entre os candidatos): {recall*100:.1f}%")

print("\n=== Resultados pooled (duas janelas) ===")
tab = []
for mth in METHODS:
    tab.append({"metodo": mth, "HR@5": R[f"{mth}_hr5"].mean(), "HR@10": R[f"{mth}_hr10"].mean(), "MRR@10": R[f"{mth}_mrr"].mean()})
tab = pd.DataFrame(tab)
print(tab.round(4).to_string(index=False))
print("\nPor janela (HR@10):")
print(R.groupby("janela")[[f"{m}_hr10" for m in METHODS]].mean().round(4).T.to_string())

base_names = ["pop_global", "pop1h", "pop3h", "pop24h", "mais_novos"]
best_base = max(base_names, key=lambda m: R[f"{m}_hr10"].mean())
print(f"\nMelhor baseline (por HR@10 pooled): {best_base}")

# bootstrap por sessao
sess_ids, inv = np.unique(R["session_id"].values, return_inverse=True)
ns = len(sess_ids)


def per_session(col):
    return np.bincount(inv, weights=R[col].values, minlength=ns)


cnt_s = np.bincount(inv, minlength=ns).astype(float)
B = 2000
bidx = rng.integers(0, ns, size=(B, ns))


def boot_diff(colA, colB):
    a, b = per_session(colA), per_session(colB)
    d = []
    for bi in bidx:
        d.append((a[bi].sum() - b[bi].sum()) / cnt_s[bi].sum())
    return np.percentile(d, [2.5, 97.5])


d10 = R["hibrido_hr10"].mean() - R[f"{best_base}_hr10"].mean()
lo, hi = boot_diff("hibrido_hr10", f"{best_base}_hr10")
dm = R["hibrido_mrr"].mean() - R[f"{best_base}_mrr"].mean()
print(f"\nHibrido - {best_base} | HR@10: {d10*100:+.2f} pp  IC95% [{lo*100:+.2f}, {hi*100:+.2f}] | MRR@10: {dm:+.4f}")
for j in (1, 2):
    sub = R[R["janela"] == j]
    print(f"  janela {j}: HR@10 hibrido {sub['hibrido_hr10'].mean():.4f} vs {best_base} {sub[f'{best_base}_hr10'].mean():.4f} "
          f"(dif {(sub['hibrido_hr10'].mean()-sub[f'{best_base}_hr10'].mean())*100:+.2f} pp)")

print("\nPor posicao do clique alvo (HR@10):")
R["pos_seg"] = np.where(R["pos"] == 1, "2o clique", "3o+ clique")
print(R.groupby("pos_seg")[["hibrido_hr10", f"{best_base}_hr10", "conteudo_hr10", "transicao_hr10"]].mean().round(4).to_string())

print("\nCOMPONENTES ISOLADOS vs melhor baseline (diferenca HR@10 em pp):")
for m in ("conteudo", "transicao"):
    print(f"  {m}: {(R[f'{m}_hr10'].mean()-R[f'{best_base}_hr10'].mean())*100:+.2f} pp")

print("\n=== Veredito pelos criterios fixados ===")
ok_a = recall >= 0.80
wins = all((R[R['janela'] == j]['hibrido_hr10'].mean() - R[R['janela'] == j][f'{best_base}_hr10'].mean()) > 0 for j in (1, 2))
ok_b = (d10 >= 0.02) and (lo > 0) and wins
ok_c = dm >= 0
print(f"(a) recall >= 80%: {recall*100:.1f}% -> {'OK' if ok_a else 'FALHA'}")
print(f"(b) ganho HR@10 >= 2pp, IC95% inferior > 0 e positivo nas 2 janelas: {d10*100:+.2f} pp, [{lo*100:+.2f}] -> {'OK' if ok_b else 'FALHA'}")
print(f"(c) MRR@10 nao pior: {dm:+.4f} -> {'OK' if ok_c else 'FALHA'}")
print("[EXPLORATORIO POS-HOC: hibrido com feature pop1] VEREDITO:", "CONTINUAR" if (ok_a and ok_b and ok_c) else "NAO CONTINUAR como recomendador")
