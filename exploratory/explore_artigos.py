# %%

import pandas as pd
import numpy as np
import pickle
# %%
df = pd.read_csv('../data/articles_metadata.csv')
assert (df["article_id"].to_numpy() == np.arange(len(df))).all(), "article_id != índice da linha"
# %%
# Lista de permissão mínima: só os pares que o arquivo realmente pede.
# (No numpy 2.x o módulo vira "numpy._core.multiarray"; se falhar, ajuste aqui.)
PERMITIDOS = {
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
}

class UnpicklerSeguro(pickle.Unpickler):
    """Só deixa o pickle pedir os pares (módulo, nome) de PERMITIDOS; recusa o resto."""
    def find_class(self, module, name):
        if (module, name) not in PERMITIDOS:
            raise pickle.UnpicklingError(f"Bloqueado: {module}.{name}")
        return super().find_class(module, name)

with open("../data/articles_embeddings.pickle", "rb") as f:
    embeddings = UnpicklerSeguro(f).load()
# %%
assert embeddings.shape == (364047, 250), embeddings.shape
assert len(df) == len(embeddings), "metadata e embeddings com tamanhos diferentes"
# %%
normas = np.linalg.norm(embeddings, axis=1,keepdims=True)
assert (normas > 0).all(), "há linhas com norma zero"

results = embeddings / normas
assert np.allclose(np.linalg.norm(results, axis=1), 1, atol=1e-5), "normas não ficaram em 1"
print("ok:", results.shape, results.dtype)
# %%
