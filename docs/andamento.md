# Andamento da EDA

Atualizado em 16/12/2026. O código oficial está em `exploratory/EDA.py`.

## Resultados

| Item | Resultado |
|---|---|
| (a) Cliques por sessão | média 2,85, mediana 2, p90 4, máximo 124 |
| (b) Concentração por artigo | top 1% (455 artigos) = 67,9% dos cliques; top 10% = 94,2%; 53,8% dos artigos (24.506 de 45.542) têm 1 clique. Gráfico: curva de concentração com eixo x em log |
| (c) Idade do artigo no clique | mediana 8,0 h; 87,7% dos cliques em artigos com até 24 h; 3,4% acima de 72 h (fora do corte do gráfico) |
| (d) Hora do dia, cliques | vale às 3h em Brasília e às 6h em UTC: os timestamps dos cliques estão em UTC |
| (d) Hora do dia, criação (45.542 artigos, 1 linha por artigo) | vale à 0h em Brasília e às 3h em UTC. Só indício: publicar e ler são comportamentos diferentes |

## Problema → decisão

| Problema | Decisão |
|---|---|
| 3.527 idades negativas (0,118%; 305 abaixo de −24 h) | Zerar a idade (`clip(lower=0)`), manter o clique e sinalizar em `idade_negativa`. O clique é real, o erro está no `created_at_ts`. Descartar mudaria a contagem dos itens (a) e (b) |
| `clicks_sample.csv` dava conclusões erradas (93% dos cliques na hora 3 UTC) | Usar sempre os 385 arquivos. A amostra só serve para testar código |
| Degrau seco em 3,0 h na idade do artigo (quase ninguém clica nas 3 primeiras horas) | **Hipótese testada e rejeitada**, veja abaixo. Manter `created_at_ts` sem correção. Anomalia investigada, não explicada |

## Investigação do degrau de 3 h
- **Hipótese:** `created_at_ts` seria o relógio de Brasília gravado como se fosse UTC.
- **Previsão (escrita antes de rodar):** degrau em ~3,0 h para artigos criados antes de 15/10/2017 00:00 (valor bruto)
  e em ~2,0 h depois (horário de verão), tolerância ±0,25 h.
- **Critério do degrau:** histograma de 10 min entre 0 e 24 h; início da primeira faixa acima de 10% do pico.
- **Resultado:** antes = 3,00 h (44.100 artigos, 2.740.587 cliques); depois = 2,33 h (1.442 artigos, 243.999 cliques),
  e no gráfico o degrau principal continua em 3 h nos dois grupos. **Hipótese rejeitada.**
- Histograma fino de 2 h a 4 h: a contagem quadruplica numa única faixa de 10 min, em 3,00 h (borda seca).
- Lição: antes de subtrair dois timestamps, validar a origem e o fuso de cada campo.

## Onde paramos
**Próxima etapa: histograma fino da idade, de 0 a 8 h, em faixas de 10 minutos** (unidade = clique, não artigo).
- [x] Passo 1: coluna `idade_bruta` (clique − criação, em horas) em `cliques_meta`. Já está no `EDA.py` e no `teste.py`.
- [ ] Passo 2: limitar a idade a 0–8 h.
- [ ] Passo 3: bordas fixas `np.arange(0, 8 + 1e-9, 1/6)` (48 faixas de 10 min) e contar os cliques de cada faixa.
- [ ] Passo 4: gráfico de barras com contagem, linha em 3 h, título com a conclusão, e imprimir a % de cliques entre 0 e 3 h.
- Usar `idade_bruta` (não `idade_horas`, que teve as negativas zeradas e criaria uma barra falsa na primeira faixa).
- Depois disso, seguir o plano da Parte 2 do EDA com o usuário.
