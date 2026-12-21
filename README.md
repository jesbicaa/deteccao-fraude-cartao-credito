# Detecção de Fraude em Cartão de Crédito

Projeto desenvolvido para detectar transações fraudulentas em um cenário de alto desbalanceamento de classes, priorizando métricas adequadas ao problema e explicabilidade do modelo.

## 1. O Problema e o Desbalanceamento
A base contém transações reais de cartão de crédito, onde:
- **~99,83%** são transações normais (`Class = 0`)
- **~0,17%** são fraudes (`Class = 1`)

Por isso, a **acurácia engana**: um modelo trivial que sempre prevê "não é fraude" acerta mais de 99% das vezes, mas falha completamente em proteger o cliente. O foco da avaliação foi direcionado à **classe de fraude**:
- **Recall**: proporção de fraudes reais que o modelo conseguiu detectar.
- **Precisão**: proporção de alertas de fraude que eram fraudes reais.
- **F1-Score**: equilíbrio entre recall e precisão.
- **Curva Precisão-Recall (PR-AUC)**: principal curva de avaliação para dados desbalanceados.

## 2. Preparação dos Dados
- Os dados são carregados diretamente via URL (`pd.read_csv`), sem versionar o arquivo CSV no repositório.
- Aplicação de `np.log1p` na variável `Amount` (`Amount_log`) para suavizar valores extremos.
- Divisão em treino e teste (`80/20`) com `stratify=y` para preservar a proporção original de fraudes em ambos os conjuntos.
- Padronização com `StandardScaler` ajustado exclusivamente nos dados de treino.

## 3. Comparação entre Modelos
| Modelo | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) | PR-AUC |
|---|---|---|---|---|
| Regressão Logística (Baseline) | [valor] | [valor] | [valor] | [valor] |
| Random Forest (`class_weight='balanced'`) | [valor] | [valor] | [valor] | [valor] |
| XGBoost (`scale_pos_weight`) | [valor] | [valor] | [valor] | [valor] |

## 4. Pipeline, Limiar de Decisão e Explicabilidade (SHAP)
- **Pipeline e GridSearchCV**: padronização e modelo foram integrados em um `Pipeline`, com busca de hiperparâmetros otimizando o **recall**.
- **Limiar de decisão**: redução do limiar de `0.5` para `0.3` para aumentar a captura de fraudes, analisando o impacto no recall e na precisão.
- **SHAP**: análise global (`summary_plot`) e individual (`waterfall`) identificando quais componentes PCA (como `[ex.: V14, V4, V12]`) mais empurraram uma transação para a classe de fraude.

## Como Executar
1. Abra o notebook `deteccao_fraude_cartao.ipynb` no Google Colab ou Jupyter.
2. Execute as células em ordem — a base de dados é baixada automaticamente pelo link oficial.
