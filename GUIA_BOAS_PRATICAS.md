# 📚 Guia de Boas Práticas - Machine Learning em Casa

## 🎯 Quick Start (5 minutos)

```bash
# 1. Instalar dependências
pip install pandas scikit-learn matplotlib numpy

# 2. Colocar arquivos no mesmo diretório:
# - prever_notas.py
# - dados_estudo.csv

# 3. Executar
python3 prever_notas.py
```

---

## 📖 Conceitos Importantes

### 1️⃣ Aprendizado Supervisionado vs Não Supervisionado

| **Aspecto** | **Supervisionado** | **Não Supervisionado** |
|---|---|---|
| **Dados** | Com rótulos (labels) | Sem rótulos |
| **Objetivo** | Prever valores | Descobrir padrões |
| **Exemplo** | Regressão Linear | K-Means |
| **Uso** | Previsões | Segmentação |

### 2️⃣ Regressão Linear (Supervisionada)
- **Objetivo:** Prever um valor contínuo
- **Equação:** y = mx + b
- **Exemplo:** Prever preço baseado em metragem
- **Script:** `prever_notas.py`

### 3️⃣ K-Means Clustering (Não Supervisionada)
- **Objetivo:** Agrupar dados similares
- **Padrão:** Centróides convergem
- **Exemplo:** Segmentar clientes
- **Script:** `kmeans_clustering.py`

---

## 🔬 Estrutura de um Projeto ML

```
projeto_ml/
├── dados.csv              # Dataset com dados rotulados
├── modelo.py              # Script principal
├── preprocessamento.py    # (opcional) Limpeza de dados
├── requirements.txt       # Dependências (pip freeze)
└── resultados/
    ├── modelo_treinado.pkl
    └── grafico.png
```

---

## 📊 Métricas de Avaliação

### Para Regressão (Prever Valores)

**R² Score**
- Mede quanto o modelo explica a variância
- Range: 0 a 1 (1 = perfeito)
- Interpretação:
  - > 0.90 = Excelente
  - > 0.70 = Bom
  - < 0.50 = Ruim

```python
from sklearn.metrics import r2_score
r2 = r2_score(y_real, y_predito)
print(f"R² = {r2:.4f}")
```

**MAE (Erro Médio Absoluto)**
- Média dos erros em valores absolutos
- Unidade: mesma do y
- Mais interpretável

```python
from sklearn.metrics import mean_absolute_error
mae = mean_absolute_error(y_real, y_predito)
print(f"MAE = {mae:.2f}")
```

**RMSE (Raiz do Erro Quadrático Médio)**
- Penaliza erros maiores
- Sensível a outliers

```python
from sklearn.metrics import mean_squared_error
rmse = np.sqrt(mean_squared_error(y_real, y_predito))
print(f"RMSE = {rmse:.2f}")
```

### Para Clustering (Segmentação)

**Silhueta Score**
- Range: -1 a 1
- > 0.5 = Bom agrupamento
- < 0 = Sobreposição de clusters

```python
from sklearn.metrics import silhouette_score
sil = silhouette_score(X, labels)
print(f"Silhueta = {sil:.3f}")
```

**Método do Cotovelo**
- Gráfico de inércia vs k
- Procura pelo "cotovelo" (mudança de inclinação)

---

## 🛠️ Pré-processamento de Dados

### 1. Normalização (StandardScaler)
Coloca dados na mesma escala (média=0, desvio=1)

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

**Por que?**
- K-Means é sensível à escala
- Algoritmos convergem mais rápido

### 2. Divisão em Treino/Teste
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

modelo.fit(X_train, y_train)
score = modelo.score(X_test, y_test)
```

### 3. Tratamento de Valores Faltantes
```python
# Remover linhas com NaN
df = df.dropna()

# Preencher com média
df.fillna(df.mean(), inplace=True)
```

---

## 💡 Dicas de Boas Práticas

### ✅ FAÇA:

1. **Entenda seus dados**
```python
print(df.describe())
print(df.info())
print(df.isnull().sum())
```

2. **Use random_state para reprodutibilidade**
```python
modelo = LinearRegression()
kmeans = KMeans(random_state=42)
```

3. **Normalize dados antes de clustering**
```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

4. **Visualize resultados**
```python
import matplotlib.pyplot as plt
plt.scatter(X, y)
plt.show()
```

5. **Valide cruzada (Cross-Validation)**
```python
from sklearn.model_selection import cross_val_score
scores = cross_val_score(modelo, X, y, cv=5)
print(f"Score médio: {scores.mean():.3f}")
```

### ❌ NÃO FAÇA:

1. ❌ Treinar e testar com os mesmos dados
```python
# ERRADO
modelo.fit(X, y)
score = modelo.score(X, y)  # Overfitting!
```

2. ❌ Esquecer de normalizar em K-Means
```python
# ERRADO
kmeans = KMeans(n_clusters=3)
kmeans.fit(X)  # X não está normalizado!
```

3. ❌ Usar muitas features (curse of dimensionality)
```python
# ERRADO: 100 features para 50 amostras
# Solução: use PCA ou feature selection
```

4. ❌ Ignorar outliers
```python
# Verifique outliers
print(df.describe())
# Remova ou trate
df = df[(df['coluna'] < threshold)]
```

---

## 🔄 Workflow Típico de ML

```
1. Carregar Dados
   ↓
2. Exploração (EDA)
   ↓
3. Limpeza
   ↓
4. Feature Engineering
   ↓
5. Normalização
   ↓
6. Divisão Treino/Teste
   ↓
7. Treinar Modelo
   ↓
8. Avaliar
   ↓
9. Ajustar Hiperparâmetros
   ↓
10. Deploy/Produção
```

---

## 📈 Experimentos Sugeridos

### Experimento 1: Comparar Algoritmos
```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

modelos = {
    'Linear': LinearRegression(),
    'Random Forest': RandomForestRegressor(),
    'SVR': SVR()
}

for nome, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    score = modelo.score(X_test, y_test)
    print(f"{nome}: R² = {score:.4f}")
```

### Experimento 2: Otimizar Hiperparâmetros
```python
from sklearn.model_selection import GridSearchCV

params = {
    'n_clusters': [2, 3, 4, 5, 6],
    'max_iter': [100, 300, 500]
}

grid = GridSearchCV(KMeans(), params, cv=5)
grid.fit(X)
print(f"Melhor k: {grid.best_params_['n_clusters']}")
```

### Experimento 3: Adicionar Features
```python
# Original: apenas gasto_anual
# Novo: gasto_anual + frequencia + dias_desde_compra

df['dias_desde_compra'] = ...
X = df[['gasto_anual', 'frequencia', 'dias_desde_compra']]
```

---

## 🐛 Debug & Troubleshooting

### Problema: Modelo ruim (baixo R²)
**Causas possíveis:**
- Dados insuficientes
- Features irrelevantes
- Relacionamento não-linear (use polinomial)
- Outliers

**Soluções:**
```python
# Adicione mais dados
# Use PolyFeatures
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

# Remova outliers
df = df[(df['coluna'] > Q1 - 1.5*IQR) & (df['coluna'] < Q3 + 1.5*IQR)]
```

### Problema: K-Means não converge
**Causas:**
- Dados não normalizados
- Muitos clusters
- Random state

**Soluções:**
```python
# Normalize
X_scaled = StandardScaler().fit_transform(X)

# Aumente iterações
kmeans = KMeans(n_clusters=3, max_iter=500)

# Use n_init
kmeans = KMeans(n_clusters=3, n_init=20)
```

### Problema: Overfitting (alto treino, baixo teste)
**Soluções:**
- Regularização (L1, L2)
- Menos features
- Mais dados
- Validação cruzada

```python
from sklearn.linear_model import Ridge
modelo = Ridge(alpha=1.0)  # Regularização L2
```

---

```bash
# Gerar requirements.txt
pip freeze > requirements.txt

# Alguém pode instalar com:
pip install -r requirements.txt
```

---
