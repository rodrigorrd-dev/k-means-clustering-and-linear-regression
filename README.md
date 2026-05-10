# 🤖 Machine Learning - Exemplos Práticos em Casa

Bem-vindo! Este pacote contém exemplos executáveis de **Machine Learning Supervisionado** que você pode rodar no seu computador pessoal.

---

## 📦 Arquivos Inclusos

### 1. `prever_notas.py` ⭐ (Supervisionado)
Script completo de **Regressão Linear** que treina um modelo para prever notas finais baseado em horas de estudo.

**O que faz:**
- ✓ Carrega dados do CSV
- ✓ Treina um modelo de regressão linear
- ✓ Mostra métricas de desempenho (R², MAE, RMSE)
- ✓ Faz previsões interativas
- ✓ Gera um gráfico profissional

### 2. `dados_estudo.csv`
Arquivo com 18 exemplos de **dados rotulados** (horas de estudo vs notas finais).

```
horas,nota
1,45
2,50
2.5,55
...
10,100
```

### 3. `kmeans_clustering.py` (Não Supervisionado)
Script de **K-Means Clustering** que agrupa dados sem rótulos (opcional).

### 4. `dados_clientes.csv`
Dados de clientes para o clustering (opcional).

---

## 🚀 Como Executar

### Pré-requisitos
Você precisa ter Python 3 instalado. [Baixe aqui](https://www.python.org/downloads/)

### Instalação de Dependências

Abra o terminal/prompt de comando e execute:

```bash
pip install pandas scikit-learn matplotlib numpy
```

**Ou (se o anterior não funcionar):**
```bash
pip3 install pandas scikit-learn matplotlib numpy
```

### Executar o Script de Regressão Linear

1. Coloque os 3 arquivos no **mesmo diretório**:
   - `prever_notas.py`
   - `dados_estudo.csv`
   - (opcional) `kmeans_clustering.py`

2. Abra o terminal naquela pasta

3. Execute:
```bash
python3 prever_notas.py
```

**Você verá:**
- ✓ Os dados sendo carregados
- ✓ O modelo sendo treinado
- ✓ Métricas de desempenho
- ✓ Previsões automáticas
- ✓ Opção de fazer previsões personalizadas (digite horas de estudo)
- ✓ Um gráfico salvo como `grafico_regressao.png`

### Exemplo de Saída

```
🤖 MACHINE LEARNING - REGRESSÃO LINEAR
======================================================================

📊 PASSO 1: Carregando dados...
   ✓ Arquivo carregado: dados_estudo.csv
   ✓ Total de registros: 18

📐 Parâmetros do Modelo:
   • Coeficiente (m): 6.3127
   • Intercepto (b):  41.2663
   • Equação: nota = 6.3127 * horas + 41.2663

🎯 R² Score: 0.9814 (Excelente!)
```

---

## 📊 Entendendo os Resultados

### R² Score (Coeficiente de Determinação)
- **1.0** = Perfeito (modelo prevê 100% dos dados)
- **> 0.80** = Excelente
- **> 0.60** = Bom
- **> 0.40** = Moderado
- **< 0.40** = Ruim

No nosso exemplo: **0.9814 = Excelente!**

### MAE (Erro Médio Absoluto)
Quanto em média o modelo errou:
- Nosso modelo: **1.94 pontos**
- Significa que em média, a previsão desvia 1.94 pontos da nota real

### RMSE (Raiz do Erro Quadrático)
Similar ao MAE, mas penaliza erros maiores:
- Nosso modelo: **2.29 pontos**

---

## 💡 Personalizando o Dataset

Você pode criar seus próprios dados! Edite o `dados_estudo.csv`:

```csv
horas,nota
1,50
2,55
3,65
...
```

Salve e execute `python3 prever_notas.py` novamente!

---

## 🎯 Caso de Uso Real

**Cenário:** Um professor quer prever a nota de alunos baseado em horas de estudo.

**Dataset:** 18 alunos com dados históricos
- Aluno 1: 1 hora → nota 45
- Aluno 2: 2 horas → nota 50
- ...
- Aluno 18: 10 horas → nota 100

**Previsão:** Um novo aluno estudou 7.5 horas
- **Modelo prevê:** ~88.61 pontos

---

## 🧪 Experimentos

### Experimento 1: Adicionar mais dados
1. Copie dados reais de sua turma no `dados_estudo.csv`
2. Execute o script
3. Veja se o modelo fica melhor ou pior

### Experimento 2: Mudar o algoritmo
Substitua `LinearRegression()` por:
```python
from sklearn.ensemble import RandomForestRegressor
modelo = RandomForestRegressor()
```

### Experimento 3: Testar com outras variáveis
Adicione coluna de "horas de sono":
```
horas,sono,nota
1,6,45
2,7,50
...
```

---

## 🐛 Troubleshooting

### Erro: "No module named 'pandas'"
**Solução:**
```bash
pip install pandas
```

### Erro: "File not found: dados_estudo.csv"
**Solução:** Verifique se o arquivo está no mesmo diretório do `.py`

### Erro: "Invalid literal for float"
**Solução:** Verifique se o CSV não tem caracteres especiais

---

## 📚 Conceitos Aprendidos

✓ **Aprendizado Supervisionado:** Treinar com dados rotulados
✓ **Regressão Linear:** Encontrar a melhor reta que descreve os dados
✓ **Métricas:** R², MAE, RMSE para avaliar modelos
✓ **Predição:** Usar o modelo treinado para novas entradas
✓ **Visualização:** Plotar dados e resultados

---

## 🎓 Para Aprender Mais

- **Documentação scikit-learn:** https://scikit-learn.org/
- **Kaggle (datasets grátis):** https://www.kaggle.com/
- **YouTube:** Busque "Machine Learning Python Tutorial"
- **Livro:** "Hands-On Machine Learning" - Aurélien Géron

---

## 📝 Próximos Passos

1. ✅ Execute o script de regressão linear
2. ✅ Entenda as métricas
3. ✅ Faça previsões personalizadas
4. ✅ Modifique o dataset
5. 🔄 Tente o K-Means (clustering - não supervisionado)

---

## 👨‍💻 Autor

**Rodrigo Rodrigues**  
Apresentação: Algoritmos de Aprendizado de Máquina (Supervisionado e Não Supervisionado)

---

**Boa sorte com seus experimentos de Machine Learning! 🚀**
