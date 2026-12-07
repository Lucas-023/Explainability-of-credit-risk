# Explicabilidade de um modelo de risco de crédito (Desafio 1)

Lucas Barcelos — dezembro de 2026

Modelo CatBoost entregue (189 árvores), dados sintéticos. O `README_pt.md` traz comandos, sementes, ids e parâmetros. Os parâmetros foram fixados na validação antes de usar o teste; o que veio depois de ver o teste está indicado.

## 1. Método e escala

Usamos o TreeSHAP nativo do CatBoost 1.2.8 no modo **path-dependent** (`ShapValues`, `Regular`, 2 threads). Ele reparte a previsão de cada empresa em uma contribuição por variável (phi). Para o efeito de "não conhecer" uma variável, segue as proporções do treino em cada ramo das árvores: a referência é implícita. O `Regular` dá valores de Shapley exatos para essa definição e é determinístico; o modo `Exact` do CatBoost usa outra definição (próxima do interventional) e não foi usado. A explicação está em **log-odds**: base + soma dos phi = log-odds do modelo (erro máximo 3e-15), e a probabilidade é a sigmoide desse total. A base é −1,37 (≈ 20%). Como controle, rodamos o modo **interventional**, que substitui a variável por valores reais de empresas do treino (referência: o treino inteiro, 12.600). Escolhemos o path antes de usar o teste (nativo, determinístico, sem referência sorteada); as seções 3 a 5 confirmam no teste: nenhum domina em fidelidade, a estabilidade é quase igual e o interventional custa 14–105× mais.

## 2. Três casos

Escolhemos no teste a empresa mais próxima dos percentis 10, 50 e 90 do risco previsto (desempate: menor id). O critério, fixado antes das explicações, não usa o rótulo. Risco = chance de atraso de mais de 30 dias em até 90 dias.

| | Baixo: S0007173 | Intermediário: S0016371 | Alto: S0005455 |
|---|---|---|---|
| Risco previsto (log-odds) | 6,4% (−2,67) | 18,0% (−1,52) | 53,5% (+0,14) |
| 1º fator (phi) | valor pedido R$ 147 mil: +1,02 ↑ | receita −15% em 3 meses: +0,36 ↑ | 1 atraso em 12 meses: +0,41 ↑ |
| 2º | receita mensal R$ 154 mil: −0,54 ↓ | comprometimento 5%: −0,33 ↓ | receita −14% em 3 meses: +0,34 ↑ |
| 3º | comprometimento 1%: −0,50 ↓ | nenhum atraso: −0,31 ↓ | margem de lucro 12%: +0,23 ↑ |
| 4º | saldo médio R$ 84 mil: −0,40 ↓ | valor pedido R$ 6,7 mil: −0,20 ↓ | despesas fixas R$ 1,8 mil: +0,17 ↑ |
| 5º | receita +18% em 3 meses: −0,30 ↓ | saldo médio R$ 4,7 mil: +0,14 ↑ | receita mensal R$ 9,1 mil: +0,16 ↑ |
| demais 14 | −0,57 ↓ | +0,19 ↑ | +0,20 ↑ |

Base −1,37 + coluna = log-odds; phi está em log-odds, não em pontos percentuais. Comprometimento: parte da receita paga em dívidas. ↑ aumenta, ↓ reduz o risco.

**Para quem não conhece o método** (o ponto de partida do modelo é cerca de 20%):

- **Baixo, 6,4%, na fronteira dos 10% mais baixos.** Fatura R$ 154 mil por mês, quase nada da receita vai para dívidas, tem bom caixa e a receita cresceu. O pedido de R$ 147 mil aumenta a estimativa, mas é menos de um mês de faturamento, e a receita alta compensa parte desse efeito.
- **Intermediário, 18%, perto do meio.** A queda de 15% na receita aumentou o risco. Pouca dívida, nenhum atraso no ano e um pedido pequeno o reduziram; um lado compensou o outro.
- **Alto, 53,5%, na fronteira dos 10% mais altos.** Não há um motivo único. Um atraso no último ano, a receita 14% menor, a margem de lucro baixa e o porte pequeno se somam.

Entre as 270 empresas de estimativa mais próxima de cada caso, atrasaram 4, 18 e 51 em cada 100. A calibração no teste é razoável (erro médio de 2,5 pontos em 10 faixas), mas no risco baixo o modelo superestima um pouco (4 em 100 contra 6,4%). O rótulo de uma empresa não é a probabilidade dela: a empresa de risco alto não atrasou, e um único desfecho não confirma nem desmente 53%. **As explicações dizem como o modelo chegou ao número, não o que causa o atraso.** As despesas baixas pesam contra o caso alto porque o modelo as usa como sinal indireto do porte (Spearman 0,91 com a receita no treino), e não porque gastar mais reduziria o risco.

## 3. Fidelidade

**Critério.** Para cada caso sorteamos 100 grupos de variáveis (tamanho de 1 a 19) e "removemos" cada grupo, substituindo os valores pelos de 4.000 empresas do treino e tirando a média. Comparamos a variação real do log-odds com a soma dos phi do grupo e calculamos a correlação de Pearson entre as duas, por caso. **Mede** se a explicação prevê a reação do modelo à retirada de variáveis; **não mede** utilidade, causalidade nem estabilidade. **Hipótese:** a forma de remover precisa ser razoável. A remoção independente (marginal) ignora correlações: 24% das empresas geradas violam regras do dicionário (45% incluindo uma relação exata do gerador). Por isso, **depois de ver o teste**, repetimos descartando as empresas impossíveis e usando os 100 vizinhos mais parecidos.

| Mediana em 200 casos do teste | marginal | marginal sem impossíveis | condicional (vizinhos) |
|---|---|---|---|
| path-dependent: correlação (erro relativo*) | 0,987 (0,14) | 0,933 | 0,902 (0,39) |
| interventional: correlação | 0,992 | 0,926 | 0,877 |
| controle: phi embaralhados entre variáveis | 0,248 | 0,293 | 0,262 |

A explicação supera com folga um controle fraco (que preserva a soma dos phi). A correlação esconde a escala: no condicional, a soma dos phi erra 39% do efeito típico (*média do |erro| / média do |efeito|; controle embaralhado: 0,94). Nos grupos de 1 a 3 variáveis, o tamanho que o leigo lê, o erro mediano é de 0,03 log-odds (remoção marginal). Dentro de cada operador há um vencedor (o interventional em 99,5% dos casos no marginal, que coincide com a sua definição; o path em 96,5% no condicional), mas nenhum vence em todos: **a fidelidade de cada método depende de como se define "remover"**.

## 4. Estabilidade

Repetir dá resultados idênticos (também com 1, 2 ou 8 threads), o que só prova que não há sorteio: o modelo é uma função em degraus, e uma mudança mínima pode cruzar um limiar. Para 200 casos geramos 50 versões perturbadas: valores monetários e meses ×(1 ± até 5%); frações ± até 5% do desvio-padrão do treino. Setor, canal, prazo, atrasos e consultas fixos. Valores fora dos domínios do dicionário foram cortados no limite; versões que violam uma regra de plausibilidade foram sorteadas de novo (8,7%). ±5% é variação mensal comum, mas mudar campos correlacionados de forma independente ainda pode gerar combinações raras. Medida principal: correlação de Spearman entre os |phi| original e perturbado. **Esperado:** mudanças entre fatores quase empatados (diferença < 0,05 log-odds) ou quando a previsão muda bastante (> 0,20). **Problemático:** inverter o sinal de um fator do top-5 com |phi| > 0,10, ou reordenar o top-3 sem empate nem mudança da previsão.

Na mediana, 5 das 189 árvores trocam de folha e o Spearman é 0,986. Nenhum sinal se inverteu. O top-3 mudou em 10% das perturbações, quase sempre por empate, e 0,1% foram problemáticas. Todas tinham folga de 0,06 a 0,11, logo acima do limiar de empate (0,05): o número depende desse limiar. Com 10% de perturbação: Spearman 0,970, 0,6% problemáticas e 2 de 10.000 versões com sinal invertido. Ponto fraco: os 5 fatores mostrados ao leigo mudam em 14% das perturbações de 5%. No caso alto, despesas (+0,167), receita (+0,164) e volatilidade (+0,152) quase empatam do 4º ao 6º lugar, e o top-5 troca em 60% das versões.

## 5. Tempo

Mediana de 3 repetições após aquecimento; notebook AMD Ryzen 7 5700U, 5,6 GB, Python 3.12.10, catboost 1.2.8, 2 threads; o path não tem amostra de referência.

| Etapa | Tempo |
|---|---|
| Preparação: imports, modelo, dados (processo novo: 1,3 s) | 0,8 s |
| Explicar 1 empresa isolada (+ ~5 ms de entrada) | 4,0 ms |
| Explicar em lote de 1.000 | 0,16 ms por empresa |
| Avaliar a fidelidade de 1 caso (seção 3) | 734 ms |

O custo por empresa depende do lote: acima de 61 empresas por chamada, o CatBoost pré-calcula todas as folhas e passa a só consultá-las (a chamada custa ~120–160 ms), sem mudar os valores. **Custo × qualidade:** o interventional (referência de 12.600) custa 93 ms isolado e 17 ms em lote. Reduzir a referência dele para 2.000 empresas corta o custo de 3 a 7 vezes, mas muda o top-3 em 4% dos casos; com 100 empresas, em 24%, e o resultado passa a depender do sorteio. **Limitação:** notebook com outros programas abertos; os absolutos valem só para esta máquina, e até as razões variam (com 8 threads, o interventional ficou 3 a 4× mais lento).

## 6. Crítica e melhoria

(i) **Dados sintéticos:** o alvo vem de uma fórmula com ruído e as relações são exatas, então os resultados valem para este modelo, não para crédito real. (ii) **Correlação:** a remoção independente cria empresas impossíveis e muda qual método parece mais fiel. Pedido e receita andam juntos (Spearman 0,83), e o modelo parte o efeito do porte em +1,02 e −0,54 (caso baixo). Sete variáveis fora da fórmula do alvo recebem 7,6% da atribuição no teste. Nas despesas, que acompanham margem e porte, é uso como sinal indireto; nas demais, pode ser ruído. (Fora uma regra de plausibilidade, o gerador só serviu a isso.) (iii) **Referência:** a do path é implícita, difícil de explicar a um leigo; uma pequena e sorteada muda a resposta. (iv) **Fidelidade × utilidade:** fidelidade alta mostra que a explicação acompanha o modelo, não que ajuda quem a lê; não testamos com leigos (faltou tempo e estrutura). (v) **Estabilidade:** a ordem geral se mantém, mas a lista de 5 fatores troca em quase empates. (vi) **Causalidade:** os fatores descrevem o modelo, não o que reduz o risco real.

**Melhoria (hipótese a testar):** explicar por **grupos de variáveis definidos antes**, como capacidade de pagamento (receita, dívida, comprometimento, pedido, despesas, prazo), somando seus phi. Esperamos menos trocas por quase empate (despesas × receita), menos empresas impossíveis e menos itens a ler. Testaríamos refazendo as seções 3 e 4 com grupos e numa **avaliação com leigos**.
