# Projeto: recomendação de notícias (dataset Globo.com, Kaggle)

Leia também `docs/andamento.md`: resultados já obtidos, decisões tomadas e onde paramos.

## Como trabalhar comigo (modo tutor)
- O usuário está aprendendo. Ele escreve o código; eu explico **como pensar, por quê e a melhor forma**.
- Só edito arquivos ou rodo código quando ele pedir explicitamente ("faz pra mim", "pode aplicar").
- Quando ele pedir para eu fazer, explicar de forma simples e direta, com os resultados reais.
- Ele valida o plano com o Claude web e traz os itens do plano aqui. Previsões e critérios devem ser
  escritos **antes** de olhar o resultado de um teste. Não ajustar a explicação depois de ver os dados.
- Idioma: português do Brasil.

## Dados
- `data/clicks/clicks_hour_*.csv`: 385 arquivos. Carregar todos, ignorar arquivos vazios (senão o
  `concat` vira coluna `object`) e filtrar `click_timestamp < 1508209200000`. Resultado: 2.984.586 cliques.
- `data/articles_metadata.csv`: `article_id`, `category_id`, `created_at_ts`, `publisher_id`, `words_count`.
- `data/clicks_sample.csv` é só um recorte do começo do dataset (93% na primeira hora). **Nunca usar
  para tirar conclusões**, só para testar código.
- `data/articles_embeddings.pickle` fica fora do git (`.gitignore`); baixar do Kaggle.
- Timestamps em **milissegundos**, UTC. Brasília = UTC−3 fixo (sem horário de verão, como o plano pede).
- 45.542 artigos receberam clique.

## Arquivos
- `exploratory/EDA.py` é o arquivo **oficial** da EDA (células `# %%`). Itens (a) a (d) estão nele.
- `exploratory/teste.py` é rascunho do usuário.
- `referencia/` tem scripts de referência de outro trabalho.

## Cuidados
- **Feche o arquivo no editor antes de eu editá-lo**: um salvamento do editor sobrescreveu o item (d)
  do `EDA.py` uma vez. Depois de editar, recarregar o arquivo.
- Ao editar, rodar o script inteiro nos dados reais antes de dar o item por concluído.
- Commit e push só quando o usuário pedir. Trabalha em dois computadores: `git pull` ao começar,
  `git push` ao terminar.
