# Andamento da EDA

Atualizado em 18/12/2026. O código oficial está em `exploratory/EDA.py`.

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
  e o número medido pela função é o que vale (2,33 h, fora de 2,0 ± 0,25 h).
  **Rótulo: rejeitada pelo critério, com sinal parcial, causa não explicada.**
- **Sinal parcial:** o grupo "depois" tem 1,93% dos cliques entre 2 e 3 h, contra 0,43% no "antes".
- **Medida opcional (previsão escrita antes, não cega):** fração do "depois" em [2, 3) h dividida pela
  fração do "antes" em [3, 4) h = 1,93% / 9,18% = **0,21**. Previsto ~0,2; critério fixado: < 0,5 = mistura,
  0,8 a 1,2 = deslocamento total. Leitura: mistura (parte dos artigos segue o relógio local e parte não),
  mas o "depois" tem só 1.442 artigos, então é amostra pequena.
- **Tensão com o horário de criação:** lido como relógio local, o horário de criação dá um dia de redação
  coerente (vale às 3h, pico às 10h), mas o horário de verão não aparece limpo. Não se escolhe um lado.
- **Impacto prático:** a idade em horas fica com incerteza de ~3 h; o recall do pool mudaria cerca de 0,7 pp
  (estimativa do plano, não medida aqui). Registrado no README.
- Histograma fino de 2 h a 4 h: a contagem quadruplica numa única faixa de 10 min, em 3,00 h (borda seca).
- Lição: antes de subtrair dois timestamps, validar a origem e o fuso de cada campo.

## Histograma fino da idade, 0 a 8 h, faixas de 10 min (item d) — concluído
Unidade = clique, não artigo. Usa `idade_bruta` (não `idade_horas`, que teve as negativas zeradas e criaria uma barra falsa na primeira faixa). Código no `EDA.py`.
- 1.497.783 cliques com idade entre 0 e 8 h, em 48 faixas (a soma das faixas bate com o total).
- Só **1,5%** desses cliques caem entre 0 e 3 h (0,7% se a base for todos os 2.984.586 cliques).
- Degrau seco em 3,0 h: a faixa 2h50–3h00 tem 5.731 cliques e a seguinte (3h00–3h10) tem 23.973, ou seja 4,2 vezes mais.
- Pico por volta de 4h10 (~60 mil cliques por faixa), depois queda lenta. Confirma a borda seca em 3,00 h; continua sem explicação.

## Cliques por dia, com o dia da semana (item d) — concluído
Dia no relógio de Brasília (UTC−3). Código no `EDA.py`. Previsão escrita no código antes de rodar.
- 16 dias completos, de 01/10/2017 (dom) a 16/10/2017 (seg); a soma dá 2.984.586.
- Média: 221.370 cliques por dia útil e 109.903 por dia de fim de semana. **Razão 2,01.**
- Feriado de 12/10 (qui): 121.290 cliques, o dia útil mais baixo, no nível de um fim de semana. 13/10 (sex) ficou 22,1% abaixo dos outros dias úteis.
- Critério de quebra: desvio maior que 25% da média dos outros dias do mesmo tipo. Passaram 02/10 (+50,5%), 10/10 (+28,3%) e 12/10 (−47,6%).
- **Previsão x resultado:** período (acertou), dia útil > fim de semana (direção certa), 12/10 o dia útil mais baixo (acertou); razão prevista de 1,1 a 1,5 (errou, deu 2,01); "nenhum dia quebra o padrão" (errou, quebraram 3).
- Limitação: com 16 dias há só 2 ou 3 observações por dia da semana, então a média dos "outros dias do mesmo tipo" é instável e o critério de 25% marca mais dias do que um critério por mediana marcaria. Os picos de 02/10 e 10/10 não foram explicados.

## Usuários recorrentes (item e) — concluído
Código no `EDA.py` (duas células no fim). Previsões escritas no código antes de rodar. **Não são cegas:** o nº de usuários (~300 a 350 mil) veio da memória do dataset público, não foi medido.
- 322.793 usuários e 1.047.822 sessões (sessões distintas por `user_id`, não cliques).
- Sessões por usuário: média 3,25, mediana 2, p90 7, máximo 207. **58,1%** dos usuários têm 2 ou mais sessões.
- Sessões de teste cujo usuário já tinha sessão antes da janela: **81,8%** na janela 1 (11–12/out; 124.950 sessões, 93.022 usuários) e **84,7%** na janela 2 (15–16/out; 102.542 sessões, 78.926 usuários).
- Regra: sessão de teste = `session_start` em [t0, t0 + 48 h), t0 = 00:00 de Brasília. Sessão que começou antes de t0 e continua dentro da janela não é de teste, mas conta como histórico (o `session_start` dela é < t0). Não é vazamento para esta métrica; nas features, só valem os cliques com `click_timestamp` < t0.
- **Previsão x resultado:**

| Previsão | Faixa prevista | Resultado | Veredito |
|---|---|---|---|
| P1: % de usuários com 2+ sessões | 60% a 80% (~70%) | 58,1% | errou, por pouco |
| P2: mediana 2 e média de 2,5 a 4 | mediana 2, média 2,5 a 4 | mediana 2, média 3,25 | acertou |
| P3: janela 1, sessões com usuário já visto | 40% a 70% (~55%) | 81,8% | errou (acima) |
| P4: janela 2, idem | 50% a 80% (~65%) | 84,7% | errou (acima) |
| Direção: janela 2 maior que a 1 | janela 2 > janela 1 | +2,9 pp | acertou, por pouco |

- **Leitura:** contar por sessão dá muito mais que contar por usuário (82–85% contra 58%): quem volta gera a maior parte das sessões. Subestimei o tamanho desse efeito, a direção estava certa.
- **Decisão (escrita antes):** acima de 50%, vale usar features de histórico do usuário. Confirmada, com folga. O cold start de usuário é minoria (15–18% das sessões de teste).
- **Limitações:** os 81,8% e 84,7% são um piso, porque a base começa em 01/10 e quem tinha sessão em setembro aparece como novo. A diferença entre as janelas (+2,9 pp) é pequena, não dá para tratá-la como efeito do histórico mais longo.
- **Testes feitos antes de dar por concluído:** (1) teste sintético da função `pct_sessoes_conhecidas` com 7 usuários de resposta conhecida (inclui borda inclusiva em t0, borda exclusiva em t1, sessão que atravessa t0 e sessão futura); (2) `EDA.py` rodado inteiro nos dados reais, sem erro, com `shape` `(2984586, 4)` conferido por `assert`.
- **Registro do erro de leitura:** o `shape` `(2984586, 5)` que apareceu uma vez vinha da carga com 5 colunas; o certo para o (e) são 4.

## Onde paramos
**O código do item (d) está pronto e foi aprovado pelo Claude web** (os 5 sub-itens). Ele fica ⚠️ até as pendências abaixo.
Achado para a Fase 3: as duas janelas de teste misturam um dia forte e um fraco (11/10: 236.722 e 12/10: 121.290; 15/10: 95.520 e 16/10: 191.512). Com pouco tráfego por hora, `pop1h` fica mais ruidosa; vira um segmento na análise da Fase 5.

**Pendências do usuário (ele escreve; não escrevo por ele):**
1. Frase de ligação ao projeto de cada gráfico de (a), (b) e (d), terminando numa decisão (features, validação ou métricas). (a) e (b) ficam ⚠️ até os itens 1 e 2.
2. Previsão de 1 linha sobre (b): o que a concentração sugere sobre bater "mais clicados".
3. Texto da decisão sobre idades negativas, com a proporção (3.527 de 2.984.586 = 0,118%).
4. Feynman em 3 linhas: como sabe que os cliques estão em UTC e por que isso importa para a divisão temporal. (d) fica ⚠️ até o item 4.

**Depois:** a tabela "problema → decisão" (o item (e) já está feito e no `EDA.py`).
- Pendente de limpeza: `exploratory/teste.py` tem as mesmas células do histograma como rascunho.
