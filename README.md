# Detecção de Fraude em Cartão de Crédito

Projeto desenvolvido para detectar transações fraudulentas em um cenário de alto desbalanceamento de classes, priorizando métricas adequadas ao problema e explicabilidade do modelo.

## 1. O Problema e o Desbalanceamento
A base contém transações reais de cartão de crédito, em que apenas cerca de **0,17%** dos registros são fraudes:
- **Treino:** `0,1729%` de fraudes
- **Teste:** `0,172%` de fraudes (56.864 transações normais e 98 fraudes)

Por isso, a **acurácia engana**: todos os modelos testados atingiram `1.00` (arredondado) de acurácia, mas tiveram desempenhos muito diferentes ao detectar fraudes reais. O foco da avaliação foi direcionado à **classe de fraude**:
- **Recall**: proporção de fraudes reais que o modelo conseguiu detectar.
- **Precisão**: proporção de alertas de fraude que eram fraudes reais.
- **F1-Score**: equilíbrio entre recall e precisão.
- **Curva Precisão-Recall (PR-AUC / AP)**: principal métrica visual para dados desbalanceados.

## 2. Preparação dos Dados
- Os dados são carregados diretamente via URL (`pd.read_csv`), sem versionar o arquivo CSV no repositório.
- Aplicação de `np.log1p` na variável `Amount` (`Amount_log`) para suavizar valores extremos e remoção da coluna original `Amount`.
- Divisão em treino e teste (`80/20`) com `stratify=y` para preservar a proporção original de fraudes nos dois conjuntos.
- Padronização com `StandardScaler` ajustado exclusivamente nos dados de treino (`fit_transform`) e aplicado ao teste (`transform`).

## 3. Comparação entre Modelos
| Modelo | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) | PR-AUC (AP) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **XGBoost (`scale_pos_weight`)** | **0,8265** | 0,8710 | **0,8482** | **0,8791** | **0,9726** |
| Random Forest (`class_weight='balanced'`) | 0,7449 | **0,9605** | 0,8391 | 0,8541 | 0,9529 |
| Regressão Logística (Baseline) | 0,6531 | 0,8312 | 0,7314 | 0,7386 | 0,9595 |

### Principais Observações
- O **XGBoost** obteve o melhor equilíbrio geral, liderando em **Recall (0,8265)**, **F1-Score (0,8482)**, **PR-AUC (0,8791)** e **ROC-AUC (0,9726)**.
- O **Random Forest** alcançou a maior **Precisão (0,9605)**, mas deixou passar mais fraudes do que o XGBoost.
- A **Regressão Logística (Baseline)** serviu como ponto de partida, capturando 65% das fraudes no conjunto de teste.

## 4. Pipeline, GridSearchCV e Ajuste de Limiar
A padronização (`StandardScaler`) e a Regressão Logística foram integradas em um `Pipeline`, com otimização de hiperparâmetros via `GridSearchCV` focada em **recall**:
- **Melhores hiperparâmetros:** `{'model__C': 1.0, 'model__class_weight': 'balanced'}`
- **Melhor Recall médio na validação cruzada:** `0,9163`

Comparação de limiares de decisão no conjunto de teste (98 fraudes reais):

| Limiar | Recall | Precisão | F1-Score | Verdadeiros Negativos | Falsos Positivos | Falsos Negativos | Verdadeiros Positivos |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **0,5** | 0,9184 | 0,0603 | 0,1131 | 55.461 | 1.403 | 8 | 90 |
| **0,3** | 0,9184 | 0,0262 | 0,0510 | 53.522 | 3.342 | 8 | 90 |

**Análise do limiar:** com `class_weight='balanced'`, o modelo passou a detectar **90 das 98 fraudes** (Recall de `91,84%`). Reduzir o limiar de `0,5` para `0,3` não aumentou o número de fraudes detectadas, mas elevou os falsos positivos de **1.403 para 3.342** (derrubando a precisão de `6,03%` para `2,62%`). Portanto, o **limiar de `0,5`** é a melhor escolha para esse pipeline balanceado.

## 5. Explicabilidade (Importância das Variáveis e SHAP)
- **Importância nativa (XGBoost):** a variável **`V14`** liderou com ampla vantagem, seguida por `V4`, `V12`, `V8`, `Amount_log`, `V7`, `V20`, `V13`, `V26` e `V10`.
- **SHAP (análise global):** confirmou **`V14`**, **`V4`**, **`V12`**, **`V11`**, **`V10`** e **`V3`** entre as variáveis de maior impacto na saída do modelo. Valores baixos de `V14` (pontos azuis) empurram fortemente a previsão no sentido de fraude (valores SHAP positivos), enquanto valores altos de `V4` (pontos rosa/vermelho) também aumentam a propensão à fraude.

## 6. Evoluções em Relação à Aula Base
- Uso de `scale_pos_weight` proporcional ao desbalanceamento no **XGBoost**.
- Ajuste dos parâmetros `hue` e `set_xticks` nos gráficos do Seaborn/Matplotlib para manter as saídas do notebook limpas e sem avisos.
- Inclusão da análise comparativa de **falsos positivos vs. recall** na matriz de confusão ao testar os limiares `0,5` e `0,3`.

## Como Executar
1. Abra o notebook `deteccao_fraude_cartao.ipynb` no Google Colab ou Jupyter.
2. Execute as células em ordem — a base de dados é baixada automaticamente pelo link oficial (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`).
