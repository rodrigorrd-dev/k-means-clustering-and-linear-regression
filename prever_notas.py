#!/usr/bin/env python3
"""
Machine Learning Supervisionado - Regressão Linear
Tema: Prever Nota Final baseado em Horas de Estudo

Autor: Rodrigo Rodrigues
Disciplina: Algoritmos de Aprendizado de Máquina
Data: 2026

Instalação de dependências:
pip install pandas scikit-learn matplotlib numpy

Uso:
python3 prever_notas.py
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import os

# ============================================================================
# CONFIGURAÇÃO
# ============================================================================

# Caminho do arquivo CSV
CSV_FILE = "dados_estudo.csv"

# Verificar se o arquivo existe
if not os.path.exists(CSV_FILE):
    print(f"❌ Erro: Arquivo '{CSV_FILE}' não encontrado!")
    print(f"   Verifique se o arquivo está no mesmo diretório do script.")
    exit(1)

print("=" * 70)

#Regressão Linear é um algoritmo de aprendizado supervisionado 
# que encontra a linha reta que melhor representa a relação 
# entre variáveis — usado para prever valores numéricos contínuos.
print("🤖 MACHINE LEARNING - REGRESSÃO LINEAR")
print("=" * 70)
print()

# ============================================================================
# PASSO 1: CARREGAR E EXPLORAR OS DADOS
# ============================================================================

print("📊 PASSO 1: Carregando dados...")
df = pd.read_csv(CSV_FILE)

print(f"   ✓ Arquivo carregado: {CSV_FILE}")
print(f"   ✓ Total de registros: {len(df)}")
print(f"   ✓ Colunas: {list(df.columns)}")
print()

# Mostrar primeiros e últimos dados
print("Primeiras linhas do dataset:")
print(df.head())
print()

# Estatísticas descritivas
print("Estatísticas dos dados:")
print(df.describe())
print()

# ============================================================================
# PASSO 2: PREPARAR DADOS PARA O ALGORITMO
# ============================================================================

print("📋 PASSO 2: Preparando dados...")

# Separar features (X) e target (y)
X = df[['horas']].values      # Variável independente (entrada)
y = df['nota'].values          # Variável dependente (saída)

print(f"   ✓ X (Horas de Estudo): {X.shape}")
print(f"   ✓ y (Notas): {y.shape}")
print()

# ============================================================================
# PASSO 3: TREINAR O MODELO
# ============================================================================

print("🧠 PASSO 3: Treinando o modelo de Regressão Linear...")

# Criar instância do modelo
modelo = LinearRegression()

# Treinar com os dados
modelo.fit(X, y)

print("   ✓ Modelo treinado com sucesso!")
print()

# Mostrar os parâmetros aprendidos
print("📐 Parâmetros do Modelo:")
print(f"   • Coeficiente (m): {modelo.coef_[0]:.4f}")
print(f"   • Intercepto (b):  {modelo.intercept_:.4f}")
print(f"   • Equação: nota = {modelo.coef_[0]:.4f} * horas + {modelo.intercept_:.4f}")
print()

# ============================================================================
# PASSO 4: FAZER PREVISÕES
# ============================================================================

print("🔮 PASSO 4: Fazendo previsões no conjunto de treino...")

# Prever nos dados de treino
y_pred = modelo.predict(X)

# Mostrar algumas previsões
print("Comparação: Valor Real vs Predito")
print("-" * 50)
print(f"{'Horas':>8} | {'Nota Real':>10} | {'Nota Predita':>12} | {'Erro':>8}")
print("-" * 50)
for i in range(0, len(df), 3):  # Mostrar a cada 3 registros
    erro = y[i] - y_pred[i]
    print(f"{X[i][0]:>8.1f} | {y[i]:>10.0f} | {y_pred[i]:>12.2f} | {erro:>8.2f}")
print()

# ============================================================================
# PASSO 5: AVALIAR O MODELO
# ============================================================================

print("📈 PASSO 5: Avaliando o desempenho do modelo...")

# Calcular métricas
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y, y_pred)
r2 = r2_score(y, y_pred)

print(f"   • R² Score (Coef. Determinação):  {r2:.4f}")
print(f"     └─ Quanto melhor, mais próximo de 1.0")
print()
print(f"   • MAE (Erro Médio Absoluto):     {mae:.4f}")
print(f"     └─ Em média, errava {mae:.2f} pontos")
print()
print(f"   • RMSE (Raiz do Erro Quadrático): {rmse:.4f}")
print(f"     └─ Penaliza erros maiores")
print()

# Interpretação do R²
if r2 > 0.95:
    interpretacao = "Excelente!"
elif r2 > 0.80:
    interpretacao = "Muito bom"
elif r2 > 0.60:
    interpretacao = "Bom"
elif r2 > 0.40:
    interpretacao = "Moderado"
else:
    interpretacao = "Fraco"

print(f"🎯 Interpretação: O modelo explica {r2*100:.1f}% da variância - {interpretacao}")
print()

# ============================================================================
# PASSO 6: FAZER PREVISÕES COM NOVOS DADOS
# ============================================================================

print("🔬 PASSO 6: Previsões com novos dados...")
print()

# Exemplos de previsões
novos_dados = np.array([
    [2.5],    # 2.5 horas
    [5.0],    # 5 horas
    [7.5],    # 7.5 horas
    [10.0]    # 10 horas
])

previsoes = modelo.predict(novos_dados)

print("Previsões para novos casos:")
print("-" * 40)
print(f"{'Horas de Estudo':>18} | {'Nota Prevista':>15}")
print("-" * 40)
for horas, nota in zip(novos_dados, previsoes):
    print(f"{horas[0]:>18.1f} | {nota:>15.2f}")
print()

# ============================================================================
# PASSO 7: PREDIÇÃO INTERATIVA (OPCIONAL)
# ============================================================================

print("💬 PASSO 7: Previsão Interativa")
print("   (Digite 'sair' para encerrar)")
print()

while True:
    try:
        entrada = input("Quantas horas você estudou? (ou 'sair'): ").strip()
        
        if entrada.lower() == 'sair':
            print("Até logo!")
            break
        
        horas = float(entrada)
        
        if horas < 0:
            print("   ❌ Digite um valor positivo!")
            continue
        
        previsao = modelo.predict([[horas]])[0]
        print(f"   ✓ Com {horas} horas de estudo, você pode tirar aproximadamente {previsao:.1f} pontos!")
        print()
        
    except ValueError:
        print("   ❌ Digite um número válido!")
        continue

# ============================================================================
# PASSO 8: VISUALIZAR COM GRÁFICO
# ============================================================================

print()
print("📊 PASSO 8: Gerando gráfico...")

plt.figure(figsize=(12, 7))

# Scatter plot dos dados reais
plt.scatter(X, y, color='#065A82', s=100, alpha=0.6, label='Dados Reais', edgecolors='black', linewidth=1.5)

# Linha de regressão
X_min = X.min()
X_max = X.max()
X_linha = np.array([[X_min], [X_max]])
y_linha = modelo.predict(X_linha)
plt.plot(X_linha, y_linha, color='#02C39A', linewidth=3, label='Reta de Regressão')

# Formatação do gráfico
plt.xlabel('Horas de Estudo', fontsize=14, fontweight='bold')
plt.ylabel('Nota Final', fontsize=14, fontweight='bold')
plt.title('Machine Learning: Prever Nota baseado em Horas de Estudo\n(Regressão Linear)', 
          fontsize=16, fontweight='bold', pad=20)
plt.grid(True, alpha=0.3, linestyle='--')
plt.legend(fontsize=12, loc='lower right')

# Adicionar informações no gráfico
textstr = f'R² = {r2:.4f}\nRMSE = {rmse:.4f}\nEquação: y = {modelo.coef_[0]:.4f}x + {modelo.intercept_:.4f}'
plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=11,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plt.savefig('grafico_regressao.png', dpi=300, bbox_inches='tight')
print("   ✓ Gráfico salvo como 'grafico_regressao.png'")
# plt.show()  # Descomente esta linha se quiser ver o gráfico no seu computador

# ============================================================================
# RESUMO FINAL
# ============================================================================

print()
print("=" * 70)
print("✅ RESUMO DO TREINAMENTO")
print("=" * 70)
print()
print(f"📚 Dados usados: {len(df)} exemplos")
print(f"📐 Equação aprendida: nota = {modelo.coef_[0]:.4f} * horas + {modelo.intercept_:.4f}")
print(f"🎯 R² Score: {r2:.4f} ({interpretacao})")
print(f"📊 Erro Médio: {mae:.2f} pontos")
print()
print("🎓 Conclusão:")
print("   Este modelo de aprendizado supervisionado conseguiu aprender")
print("   a relação entre horas de estudo e notas finais!")
print()
print("=" * 70)
