# Previsão de risco de crédito com Machine Learning

Modelo que estima a **chance de um cliente não pagar um empréstimo** usando apenas informações disponíveis no momento do pedido, e que transforma essa chance em uma **decisão de crédito orientada ao lucro**.

**[Abrir o simulador de crédito](https://yuji0ka.github.io/credit-risk-lending-club/app/simulador.html)** · [EDA](https://yuji0ka.github.io/credit-risk-lending-club/01_EDA.html) · [Modelagem](https://yuji0ka.github.io/credit-risk-lending-club/02_modelagem.html)

Dados reais de empréstimos da **Lending Club**, plataforma americana de crédito, com 546 mil empréstimos de 36 meses concedidos de 2013 a 2015.

## Resultado em resumo

Aplicado a um semestre que **não foi usado em nenhuma etapa do desenvolvimento** (jul a dez/2015):

| Indicador | Aprovar todos os pedidos | Com o modelo (corte de 23%) |
|---|---|---|
| Pedidos aprovados | 100% | 86,7% |
| Inadimplência dos aprovados | 14,7% | 12,3% |
| Lucro do semestre | US$ 3,4 mi | **US$ 17,5 mi** |
| Ganho do modelo | | **+US$ 14,1 mi** |

- **Modelo escolhido:** XGBoost ajustado, com AUC de **0,691** e KS de **0,277** no teste.
- **Ordenação do risco:** a inadimplência vai de **3,1%** no grupo de clientes mais seguro a **32,0%** no mais arriscado, cerca de 10 vezes mais.
- **Regra de decisão:** recusar pedidos com chance de inadimplência **acima de 23%**, corte escolhido por maximizar o lucro, e não por uma métrica estatística.
- **Simulador:** a [página do simulador](https://yuji0ka.github.io/credit-risk-lending-club/app/simulador.html) recebe os dados de um pedido e mostra se ele seria aprovado.

![Inadimplência e lucro no teste](imagens/teste_grupos_lucro.png)

---

## Sumário
1. [O problema de negócio](#1-o-problema-de-negócio)
2. [A base de dados](#2-a-base-de-dados)
3. [Separação em treino e teste](#3-separação-em-treino-e-teste)
4. [Análise exploratória (EDA)](#4-análise-exploratória-eda)
5. [Tratamento dos dados](#5-tratamento-dos-dados)
6. [Modelos e validação cruzada temporal](#6-modelos-e-validação-cruzada-temporal)
7. [Ponto de corte e impacto financeiro](#7-ponto-de-corte-e-impacto-financeiro)
8. [Avaliação final no teste](#8-avaliação-final-no-teste)
9. [Simulador de crédito](#9-simulador-de-crédito)
10. [Conclusões, limitações e próximos passos](#10-conclusões-limitações-e-próximos-passos)
11. [Estrutura do projeto e como reproduzir](#11-estrutura-do-projeto-e-como-reproduzir)

---

## 1. O problema de negócio

**Risco de crédito** é a possibilidade de um cliente não pagar, total ou parcialmente, uma dívida. Para quem empresta, existem dois erros possíveis, e os dois custam dinheiro:

| Erro | O que acontece | Custo |
|---|---|---|
| Aprovar quem não vai pagar | O cliente para de pagar no meio do contrato | Perda de parte do valor emprestado e custos de cobrança |
| Recusar quem pagaria | O bom cliente vai para outra instituição | Perda dos juros que ele pagaria |

O objetivo é **equilibrar os dois erros**: recusar apenas quem custa mais do que rende.

**Perguntas que o projeto responde**
- Quais características estão mais associadas à inadimplência?
- É possível prever quem não vai pagar, usando só o que se sabe no pedido?
- Qual modelo usar, e a partir de que chance de inadimplência o pedido deve ser recusado?
- Quanto dinheiro o modelo gera em relação a aprovar todos os pedidos?

---

## 2. A base de dados

- **Fonte:** [Lending Club Loan Data (Kaggle)](https://www.kaggle.com/datasets/wordsforthewise/lending-club), arquivo `accepted_2007_to_2018Q4.csv.gz`.
- **Tamanho original:** mais de 2,2 milhões de empréstimos, de 2007 a 2018, com 151 colunas.

### Alvo
Criado a partir da coluna `loan_status`:
- `Fully Paid` (quitado) → **0, bom pagador**
- `Charged Off` (dívida dada como perdida) → **1, inadimplente**

Empréstimos ainda em andamento ou apenas atrasados foram excluídos, porque seu desfecho é desconhecido.

### Amostra usada: empréstimos de 36 meses concedidos entre 2013 e 2015

| Fora da amostra | Motivo |
|---|---|
| 2016 a 2018 | Muitos contratos ainda estavam em andamento quando a base foi extraída. Os que já tinham terminado eram, em boa parte, quitações antecipadas ou calotes rápidos, o que **distorceria a taxa de inadimplência**. |
| Prazo de 60 meses | Pelo prazo maior, parte dos concedidos em 2014 e 2015 ainda não tinha terminado. |
| 2012 | Quatro variáveis só passaram a ser registradas em agosto de 2012, com **51,9% de nulos** no ano, contra 0% de 2013 a 2015. Esse nulo indica falta de registro, e não uma característica do cliente. |
| Antes de 2012 | Mesma falta de registro, além de retratar um perfil de cliente mais antigo. |

**Resultado:** 546.018 empréstimos, com 14,1% de inadimplência.

### Prevenção de vazamento de dados (*data leakage*)
Cada coluna passou pelo critério: **essa informação já é conhecida no momento do pedido?**

| Grupo de colunas | Exemplos | Usada? | Motivo |
|---|---|---|---|
| Dados do pedido | renda, finalidade, valor | Sim | Informados na solicitação |
| Histórico de crédito | FICO, dívidas, contas abertas | Sim | Consultados na solicitação |
| Pagamentos | `total_rec_prncp`, `last_pymnt_d` | Não | Só existem depois da concessão |
| Cobrança e renegociação | `recoveries`, `hardship_*`, `settlement_*` | Não | Só existem depois do problema |
| FICO atualizado | `last_fico_range_*` | Não | Medido depois da concessão |
| Nota e juros da Lending Club | `grade`, `int_rate`, `installment` | Não | São o resultado da avaliação de risco da própria empresa |
| Localização | `addr_state`, `zip_code` | Não | Risco de discriminação por local de moradia |
| Identificadores e textos | `id`, `url`, `emp_title`, `desc` | Não | Sem valor preditivo ou com categorias demais |

As colunas de pagamento foram usadas **apenas para calcular o resultado financeiro** de cada empréstimo, nunca como entrada do modelo.

### Variáveis do modelo (16)

| Variável | Descrição | Tipo |
|---|---|---|
| `fico_range_low` | Nota de crédito FICO (quanto maior, melhor) | Numérica |
| `annual_inc` | Renda anual, em US$ | Numérica |
| `emprestimo_renda` | Valor do empréstimo / renda anual (criada) | Numérica |
| `dti` | % da renda mensal comprometida com dívidas | Numérica |
| `acc_open_past_24mths` | Contas de crédito abertas nos últimos 24 meses | Numérica |
| `tot_hi_cred_lim` | Limite total de crédito | Numérica |
| `total_rev_hi_lim` | Limite do crédito rotativo | Numérica |
| `num_actv_rev_tl` | Contas rotativas ativas | Numérica |
| `percent_bc_gt_75` | % dos cartões com uso acima de 75% do limite | Numérica (com nulos) |
| `mths_since_recent_inq` | Meses desde a última consulta de crédito | Numérica (com nulos) |
| `mo_sin_rcnt_tl` | Meses desde a abertura da conta mais recente | Numérica |
| `mort_acc` | Quantidade de financiamentos imobiliários | Numérica |
| `anos_credito` | Anos de histórico de crédito (criada) | Numérica |
| `emp_anos` | Anos no emprego atual (criada; 10 = 10 ou mais) | Numérica (com nulos) |
| `purpose` | Finalidade do empréstimo | Categórica |
| `home_ownership` | Situação de moradia | Categórica |

---

## 3. Separação em treino e teste

A separação foi feita **por data, e não por sorteio**, para simular o uso real: o modelo aprende com o passado e é aplicado a clientes futuros. Uma divisão por sorteio misturaria períodos e esconderia mudanças de risco ao longo do tempo.

| Conjunto | Período | Empréstimos | Inadimplência |
|---|---|---|---|
| Treino | jan/2013 a jun/2015 | 383.782 | 13,8% |
| Teste | jul a dez/2015 | 162.236 | 14,7% |

O **teste foi usado uma única vez**, na avaliação final. Todas as escolhas (variáveis, modelo, hiperparâmetros e ponto de corte) foram feitas apenas com o treino.

---

## 4. Análise exploratória (EDA)

Notebook: [`notebooks/01_EDA.ipynb`](notebooks/01_EDA.ipynb) ([versão para leitura no navegador](https://yuji0ka.github.io/credit-risk-lending-club/01_EDA.html)).

### Principais achados

**O que mais se relaciona com o risco**
- **FICO:** a inadimplência cai de 18,6% nas notas mais baixas para 5,9% nas mais altas.
- **Capacidade de pagamento:** DTI alto (10,5% → 19,4%) e empréstimo alto em relação à renda (10,9% → 18,5%) estão associados a mais risco.
- **Busca recente por crédito:** clientes que abriram muitas contas em 24 meses chegam a 20,8% de inadimplência, contra 9,5% dos que abriram poucas.
- **Finalidade:** empréstimos para pequenos negócios têm 23,0% de inadimplência, o dobro dos empréstimos para carro (11,5%).
- **Combinação de fatores:** clientes com quatro sinais de alerta (FICO abaixo de 690, DTI acima de 20, aluguel e 6 ou mais contas recentes) têm 27,9% de inadimplência, contra 6,8% dos que não têm nenhum.

![Inadimplência por faixa das variáveis numéricas](imagens/eda_risco_por_faixa.png)

**Achados contraintuitivos**
- O **valor do empréstimo**, sozinho, quase não se relaciona com o risco. O que importa é o valor **em relação à renda**.
- **Atrasos nos últimos 2 anos** pouco diferenciam os clientes (13,6% contra 15,9%), provavelmente porque os casos graves já tinham sido recusados pela Lending Club.
- **Não informar** o tempo de emprego é um sinal de alerta: 20,2% de inadimplência, contra 13,4% dos demais.

**O risco muda com o tempo**

As safras (grupos de empréstimos concedidos no mesmo semestre) pioraram: a inadimplência subiu de 12,0% no 2º semestre de 2013 para 15,1% no 1º semestre de 2015. Além disso, 57,1% dos inadimplentes param de pagar até o mês 18, a metade do contrato.

![Curva de safra](imagens/eda_safras.png)

**Impacto financeiro e risco × retorno**
- Os inadimplentes do treino causaram **US$ 331,2 milhões** em perda de principal. Cada um deixou de devolver, em média, US$ 6.253.
- São necessários cerca de **3 bons pagadores** para cobrir a perda de um inadimplente.
- **O cliente mais seguro não é o mais rentável:** a nota A da Lending Club rendeu 7,5%, enquanto as notas B a D renderam de 8,4% a 9,5%, mesmo com mais calotes. Os juros compensam parte do risco, e por isso **recusar todos os clientes arriscados não é a melhor estratégia**.

![Risco e retorno por nota](imagens/eda_risco_retorno.png)

### Seleção das variáveis
- **Information Value (IV):** mede quanto cada variável separa bons pagadores de inadimplentes. O FICO é a única com força média (0,136); as demais são fracas isoladamente, mas se complementam.
- **Population Stability Index (PSI):** comparando 2013–2014 com o 1º semestre de 2015, todas as variáveis selecionadas ficaram estáveis (PSI abaixo de 0,10).
- **Correlação:** de cada grupo de variáveis redundantes (por exemplo, uso dos cartões e uso do rotativo), foi mantida apenas uma.

---

## 5. Tratamento dos dados

Notebook: [`notebooks/02_modelagem.ipynb`](notebooks/02_modelagem.ipynb) ([versão para leitura no navegador](https://yuji0ka.github.io/credit-risk-lending-club/02_modelagem.html)).

Cada tipo de modelo recebe o tratamento mais adequado, sempre **dentro de um pipeline**, para que faixas, pesos e codificações sejam calculados apenas com os dados de treino de cada rodada (sem vazamento).

| Tema | Regressão logística | Modelos de árvore |
|---|---|---|
| Numéricas | Até 10 faixas por quantis, convertidas em **WoE** | Valor original, pois a árvore cria os próprios cortes |
| Nulos | Faixa própria | Valor -1, que nenhum cliente possui |
| Categóricas | Cada categoria convertida em **WoE** | Uma coluna 0/1 por categoria (*one-hot encoding*) |
| Outliers | Ficam na primeira ou na última faixa | Mantidos, pois a árvore considera só a ordem dos valores |
| Desbalanceamento | Proporção original mantida | Proporção original mantida |

**WoE (*Weight of Evidence*)** indica o risco de cada faixa em relação à média:

```
WoE = ln( % dos inadimplentes na faixa / % dos bons pagadores na faixa )
```

Acima de zero, a faixa é mais arriscada que a média; abaixo de zero, menos arriscada. O tratamento foi implementado na classe `FaixasWoE` ([`notebooks/modelagem_utils.py`](notebooks/modelagem_utils.py)), compatível com o scikit-learn, com suavização de +0,5 para evitar divisão por zero e WoE 0 para categorias nunca vistas no treino.

**Por que manter o desbalanceamento?** Dar mais peso aos inadimplentes (`class_weight="balanced"`) foi testado: o AUC ficou igual e a probabilidade média prevista foi para 47,5%, muito acima da inadimplência real. Como o cálculo financeiro usa a probabilidade, a proporção original foi mantida.

---

## 6. Modelos e validação cruzada temporal

### Validação cruzada temporal
Não há um conjunto fixo de validação. Dentro do treino, cada rodada treina com o passado e valida no semestre seguinte:

| Rodada | Treina em | Valida em | Clientes validados |
|---|---|---|---|
| 1 | 1º sem/2013 | 2º sem/2013 | 59.298 |
| 2 | 1º sem/2013 a 2º sem/2013 | 1º sem/2014 | 71.955 |
| 3 | 1º sem/2013 a 1º sem/2014 | 2º sem/2014 | 90.615 |
| 4 | 1º sem/2013 a 2º sem/2014 | 1º sem/2015 | 120.790 |

Assim, os modelos são comparados em quatro períodos diferentes, e é possível ver se o desempenho se mantém ao longo do tempo.

### Métricas
- **AUC:** chance de o modelo dar risco maior a um inadimplente do que a um bom pagador (0,5 = sorteio; 1 = perfeito).
- **KS:** maior separação entre as distribuições de risco de inadimplentes e de bons pagadores.
- **Precisão e recall:** com a recusa dos 20% mais arriscados (regra provisória para comparar os modelos), a parcela de recusados que eram inadimplentes e a parcela de inadimplentes recusados.
- **Probabilidade média × inadimplência real:** verifica se a chance prevista está na escala correta.

A **acurácia não foi usada**: com 86% de bons pagadores, aprovar todos já acertaria 86% dos casos sem identificar nenhum inadimplente.

### Comparação inicial (média das 4 rodadas, sem ajuste de hiperparâmetros)

| Modelo | AUC treino | AUC validação | KS | Precisão | Recall | Prob. média |
|---|---|---|---|---|---|---|
| **XGBoost** | 0,715 | **0,671** | **0,248** | 24,6% | 36,1% | 13,2% |
| Random Forest | 0,741 | 0,666 | 0,241 | 24,4% | 35,8% | 13,1% |
| Regressão logística (WoE) | 0,667 | 0,665 | 0,239 | 24,4% | 35,9% | 13,1% |
| Regressão logística com peso | 0,667 | 0,665 | 0,238 | 24,5% | 35,9% | 47,5% |
| Árvore de decisão | 0,651 | 0,632 | 0,193 | 21,8% | 31,9% | 13,0% |
| Só FICO (referência) | 0,593 | 0,594 | 0,144 | 18,1% | 26,6% | 12,9% |

Inadimplência real média da validação: 13,6%. Precisão e recall com a recusa provisória dos 20% mais arriscados.

![AUC por rodada](imagens/auc_por_rodada.png)

- O **XGBoost** venceu em todas as rodadas.
- A **regressão logística** ficou próxima e praticamente sem overfitting (treino e validação quase iguais).
- O **Random Forest** teve o maior overfitting (0,741 no treino e 0,666 na validação).
- **Combinar variáveis vale a pena:** usar só o FICO dá AUC de 0,594.

### Ajuste de hiperparâmetros
Feito com as mesmas 4 rodadas, sem usar o teste.

| Modelo | Busca | Resultado |
|---|---|---|
| Regressão logística | Grade com `n_faixas` (5, 10, 20) × `C` (0,001 a 1) | A melhor combinação ganhou apenas 0,0005 de AUC. Mantida a configuração inicial (10 faixas), mais simples |
| XGBoost | 40 combinações sorteadas (`RandomizedSearchCV`) | AUC de 0,671 → **0,674** e KS de 0,248 → **0,253** |

Configuração final do XGBoost: `max_depth=4`, `learning_rate=0,03`, `n_estimators=600`, `min_child_weight=20`, `subsample=0,6`, `colsample_bytree=1,0`, `reg_lambda=5`.

O ganho pequeno do ajuste indica que **o limite está nas informações disponíveis, e não na configuração do modelo**. O resultado de cada busca fica salvo em `dados/tunagem_*.csv`, e o notebook só refaz a busca se `RODAR_TUNAGEM = True`.

---

## 7. Ponto de corte e impacto financeiro

O modelo entrega uma **probabilidade**. A decisão depende de um **ponto de corte**: acima dele, o pedido é recusado. O corte foi escolhido pelo **maior lucro** nas 4 rodadas de validação, todas juntas.

### Lucro de cada empréstimo

```
lucro = total recebido − custo de cobrança − valor emprestado − custo do capital
```

- **Total recebido** (`total_pymnt`): tudo o que o cliente pagou, inclusive juros e o que pagou antes de parar.
- **Custo do capital:** quanto a instituição paga pelo dinheiro que empresta. A base não traz essa informação, por isso foi adotada a **premissa de 6% do valor emprestado** no contrato inteiro, o que equivale a cerca de 4,6% ao ano, já que cada dólar fica emprestado por cerca de 1,3 ano em média.

### Busca do corte
Foram testados cortes de 6% a 50%:

![Lucro por ponto de corte](imagens/lucro_por_corte.png)

| Estratégia (validação) | Corte | Aprovados | Inadimplência dos aprovados | Lucro |
|---|---|---|---|---|
| Aprovar todos | | 100% | 13,9% | US$ 103,7 mi |
| Regressão logística | 24% | 91,8% | 12,6% | US$ 110,9 mi (+7,0%) |
| **XGBoost ajustado** | **23%** | **88,5%** | **12,0%** | **US$ 113,1 mi (+9,1%)** |

### O resultado é confiável?

**Por semestre:** nos dois primeiros semestres, recusar clientes reduziu um pouco o lucro (−1,3 e −0,4 mi). Nos dois seguintes, quando a inadimplência subiu, o modelo evitou perdas (+3,0 e +8,1 mi). O modelo funciona como **proteção nos períodos ruins**.

**Sensibilidade ao custo do capital:**

| Custo do capital | Melhor corte | Ganho sobre aprovar todos |
|---|---|---|
| 0% | 45% | 0,1% |
| 3% | 31% | 0,7% |
| 6% | 23% | 9,1% |

Sem custo do dinheiro, quase não vale a pena recusar ninguém, porque a Lending Club já cobra juros maiores dos clientes arriscados. Por isso, **o corte deve ser recalculado com o custo real de cada instituição**.

---

## 8. Avaliação final no teste

O XGBoost ajustado foi treinado novamente com **todo o treino** (jan/2013 a jun/2015) e aplicado **uma única vez** ao teste (jul a dez/2015), com o corte de 23% definido na validação.

| Métrica | XGBoost ajustado | Regressão logística |
|---|---|---|
| AUC (validação → teste) | 0,674 → **0,691** | 0,665 → 0,679 |
| KS (validação → teste) | 0,253 → **0,277** | 0,239 → 0,259 |
| Corte | 23% | 24% |
| Probabilidade média prevista | 13,8% | 13,6% |
| Inadimplência real | 14,7% | 14,7% |
| Aprovados | 86,7% | 90,3% |
| Inadimplência dos aprovados | 12,3% | 13,0% |
| Precisão no corte | 30,4% | 30,9% |
| Recall no corte | 27,5% | 20,3% |
| Lucro (aprovar todos: US$ 3,4 mi) | **US$ 17,5 mi** | US$ 12,8 mi |
| Ganho sobre aprovar todos | **+US$ 14,1 mi** | +US$ 9,4 mi |

### Matriz de confusão (teste, corte de 23%)

| | Aprovado | Recusado |
|---|---|---|
| **Bom pagador** | 123.382 (89,2%): +US$ 114,9 mi | 14.991 (10,8%): deixou de ganhar US$ 23,4 mi |
| **Inadimplente** | 17.302 (72,5%): −US$ 97,4 mi | 6.561 (27,5%): **evitou perder US$ 37,5 mi** |

![Matriz de confusão](imagens/matriz_confusao.png)

**Ganho do modelo = perda evitada − receita perdida = 37,5 − 23,4 = US$ 14,1 mi.**

72,5% dos inadimplentes ainda foram aprovados. Recusar mais deles exigiria recusar muito mais bons pagadores, e como os juros compensam parte do risco, este é o equilíbrio de maior lucro.

### Outras análises do teste
- **Curva ROC e KS:** o XGBoost fica levemente acima da regressão logística em quase toda a curva. A maior separação (KS) ocorreria recusando cerca de 47% dos clientes, muito mais do que o corte por lucro (13,3%): **a melhor métrica estatística não é a melhor decisão de negócio**.
- **Calibração:** a ordem dos grupos está correta, mas o modelo **subestima um pouco o risco** nos grupos mais arriscados (no grupo 10, previu perto de 30% e a inadimplência foi de 32,0%), reflexo da piora do risco entre o treino e o teste.
- **Corte ideal no teste:** seria 17% (US$ 21,9 mi). O corte de 23% capturou cerca de 75% desse ganho máximo, o que mostra a necessidade de **revisar o corte periodicamente**.

### Importância das variáveis
Queda do AUC no teste ao embaralhar cada variável (importância por permutação):

![Importância das variáveis](imagens/importancia.png)

As três mais importantes são **contas abertas em 24 meses**, **empréstimo / renda** e **FICO**: busca recente por crédito, capacidade de pagamento e histórico. A renda sozinha ficou em 8º lugar, porque sua informação já está em "empréstimo / renda" e nos limites de crédito.

---

## 9. Simulador de crédito

O [simulador](https://yuji0ka.github.io/credit-risk-lending-club/app/simulador.html) roda o XGBoost final direto no navegador, sem Python nem servidor:

1. Preencha os dados do pedido (valor, renda, finalidade, FICO, dívidas etc.), ou escolha um perfil pronto: cliente típico ou um dos três clientes reais do teste, de risco baixo, médio e alto.
2. A página mostra na hora:
   - a **chance estimada de inadimplência**;
   - a **decisão**: aprovado se a chance for de até 23%, recusado se for maior;
   - o **grupo de risco** (1 a 10) e a inadimplência real desse grupo no teste;
   - **o que mais pesou**: quanto a chance muda quando cada informação é trocada pelo valor de um cliente típico.

**Como abrir:** acesse https://yuji0ka.github.io/credit-risk-lending-club/app/simulador.html. Para usar sem internet, baixe a pasta `app/` e abra `simulador.html` no navegador (os dois arquivos, `simulador.html` e `modelo.js`, precisam estar juntos).

**Como funciona:** a última célula de código do `02_modelagem.ipynb` chama `exportar_simulador()`, que salva as 600 árvores do XGBoost em `app/modelo.js`. O simulador percorre essas árvores em JavaScript, exatamente como o XGBoost faz, e foi conferido contra as previsões do Python.

> O simulador é uma ferramenta de estudo e não representa uma decisão real de crédito.

---

## 10. Conclusões, limitações e próximos passos

### Conclusões
- **É possível prever parte do risco** com informações do pedido: o modelo não acerta cada cliente, mas ordena bem o risco (3,1% a 32,0% de inadimplência entre os grupos).
- **O XGBoost foi o melhor modelo** em AUC, KS e lucro. A regressão logística ficou próxima e é a alternativa quando cada recusa precisa ser explicada.
- **O corte deve ser escolhido pelo lucro.** O corte de maior KS recusaria cerca de 47% dos clientes; o de maior lucro, cerca de 13%.
- **O modelo vale cerca de US$ 14 mi por semestre** no teste, principalmente por evitar perdas quando a inadimplência sobe.
- **Validar no tempo foi essencial:** o risco mudou entre o treino e o teste, algo que uma divisão por sorteio esconderia.

### Limitações
- A base contém apenas clientes **aprovados** pela Lending Club (viés de seleção). O modelo não conhece o perfil dos recusados, e o FICO mínimo é 660.
- Dados de empréstimos de 36 meses nos EUA, de 2013 a 2015: não se aplicam diretamente a outros produtos, períodos ou ao Brasil.
- O custo do capital de 6% é uma premissa, e o lucro não considera o tempo até o recebimento.
- O corte considera apenas o risco, e não a taxa de juros de cada contrato.
- O teste cobre um único semestre.

### Próximos passos
- **Monitoramento:** acompanhar o PSI das variáveis, o AUC e o KS de cada safra e a calibração, recalibrando as probabilidades e revisando o corte quando necessário.
- **Precificação (*pricing*):** combinar a chance de inadimplência com a taxa de juros, para decidir não só quem aprovar, mas a que preço.
- **Inferência de rejeitados:** estimar o comportamento dos clientes recusados, para reduzir o viés de seleção.
- **Explicação individual:** usar SHAP para justificar cada recusa.
- **Novas informações:** dados de comportamento de pagamento tendem a melhorar mais o modelo do que trocar de algoritmo.

---

## 11. Estrutura do projeto e como reproduzir

```
projeto-credito/
├── README.md
├── requirements.txt
├── 01_EDA.html                  # EDA para leitura no navegador
├── 02_modelagem.html            # modelagem para leitura no navegador
├── app/
│   ├── simulador.html           # simulador de crédito
│   └── modelo.js                # XGBoost final exportado (gerado pelo notebook 03)
├── imagens/                     # gráficos usados neste README
├── dados/                       # não vai para o GitHub (gerada pelos notebooks)
└── notebooks/
    ├── 01_EDA.ipynb             # etapas 1 a 4: problema, base, separação e EDA
    ├── 02_modelagem.ipynb       # etapas 5 a 8: tratamento, modelos, corte, teste e conclusões
    ├── EDA_utils.py             # funções de gráficos e formatação
    └── modelagem_utils.py       # WoE, validação cruzada temporal, métricas e exportação
```

### Passo a passo
1. **Ambiente:** Python 3.13 e as bibliotecas do `requirements.txt`:
   ```
   pip install -r requirements.txt
   ```
2. **Base:** baixe `accepted_2007_to_2018Q4.csv.gz` no [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) e ajuste a variável `CAMINHO` na primeira célula de código do `01_EDA.ipynb` para o local do arquivo.
3. **EDA:** rode `notebooks/01_EDA.ipynb`. Ele gera `dados/base_modelagem.parquet` (base tratada) e `dados/resultado_financeiro.parquet` (resultado de cada empréstimo, usado só no cálculo do lucro).
4. **Modelagem:** rode `notebooks/02_modelagem.ipynb`. Na primeira execução, a busca de hiperparâmetros leva cerca de 10 minutos e fica salva em `dados/tunagem_*.csv`; nas seguintes, o notebook inteiro leva cerca de 3 minutos. A última célula gera `app/modelo.js`.
5. **Simulador:** abra `app/simulador.html` no navegador.

### Tecnologias
Python, pandas, NumPy, scikit-learn (pipelines, transformadores próprios, validação cruzada, busca de hiperparâmetros), XGBoost, Matplotlib, seaborn, Jupyter, HTML, CSS e JavaScript.
