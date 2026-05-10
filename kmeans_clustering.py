#!/usr/bin/env python3
"""
Machine Learning Não Supervisionado - K-Means Clustering
Tema: Agrupar Clientes por Comportamento de Compra

Autor: Rodrigo Rodrigues
Disciplina: Algoritmos de Aprendizado de Máquina

Instalação:
pip install pandas scikit-learn matplotlib numpy

Uso:
python3 kmeans_clustering.py
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import os

# ============================================================================
# CONFIGURAÇÃO
# ============================================================================

CSV_FILE = "dados_clientes.csv"

# Verificar se arquivo existe
if not os.path.exists(CSV_FILE):
    print(f"⚠️  Arquivo '{CSV_FILE}' não encontrado!")
    print("   Criando arquivo de exemplo...")
    
    # Criar dados de exemplo
    np.random.seed(42)
    dados = {
        'gasto_anual': np.random.normal(5000, 2000, 30),
        'frequencia_compra': np.random.normal(15, 5, 30),
    }
    df = pd.DataFrame(dados)
    df['gasto_anual'] = df['gasto_anual'].clip(500, 15000)
    df['frequencia_compra'] = df['frequencia_compra'].clip(1, 40).astype(int)
    df.to_csv(CSV_FILE, index=False)
    print(f"   ✓ Arquivo criado: {CSV_FILE}")
else:
    df = pd.read_csv(CSV_FILE)

print("=" * 70)
print("🤖 MACHINE LEARNING - K-MEANS CLUSTERING (NÃO SUPERVISIONADO)")
print("=" * 70)
print()

# ============================================================================
# PASSO 1: CARREGAR E EXPLORAR DADOS
# ============================================================================

print("📊 PASSO 1: Carregando dados...")
print(f"   ✓ Total de clientes: {len(df)}")
print(f"   ✓ Features: {list(df.columns)}")
print()

print("Amostra dos dados:")
print(df.head(10))
print()

print("Estatísticas:")
print(df.describe())
print()

# ============================================================================
# PASSO 2: PREPARAR DADOS (NORMALIZAÇÃO)
# ============================================================================

print("📋 PASSO 2: Preparando dados...")

# Extrair features
X = df.values

# Normalizar os dados (importante para K-Means)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"   ✓ Dados normalizados (média=0, desvio=1)")
print(f"   ✓ Shape: {X_scaled.shape}")
print()

# ============================================================================
# PASSO 3: ENCONTRAR NÚMERO ÓTIMO DE CLUSTERS
# Cluster é a ideia de conjunto de itens que são mais parecidos entre si.
# ============================================================================

print("🔍 PASSO 3: Encontrando número ótimo de clusters...")
print("   (Testando k=1 até k=6)")
print()

inertias = []
silhouette_scores = []
k_values = range(1, 7)

for k in k_values:
    kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_temp.fit(X_scaled)
    inertias.append(kmeans_temp.inertia_)
    
    if k > 1:
        sil_score = silhouette_score(X_scaled, kmeans_temp.labels_)
        silhouette_scores.append(sil_score)
    else:
        silhouette_scores.append(0)
    
    print(f"   k={k}: Inércia={kmeans_temp.inertia_:.2f}, Silhueta={silhouette_scores[-1]:.3f}")

print()

# Encontrar melhor k usando silhueta
best_k = np.argmax(silhouette_scores[1:]) + 2
print(f"🎯 Número ótimo de clusters: k={best_k}")
print()

# ============================================================================
# PASSO 4: TREINAR MODELO COM K ÓTIMO.
# (K-Means algoritmo de clusterização (agrupamento) não supervisionado )
# Ele agrupa dados em K grupos
# ============================================================================

print(f"🧠 PASSO 4: Treinando K-Means com k={best_k}...")

modelo = KMeans(n_clusters=best_k, random_state=42, n_init=10)
clusters = modelo.fit_predict(X_scaled)

print(f"   ✓ Modelo treinado!")
print(f"   ✓ Inércia final: {modelo.inertia_:.2f}")
print(f"   ✓ Silhueta Score: {silhouette_score(X_scaled, clusters):.3f}")
print()

# ============================================================================
# PASSO 5: ANALISAR CLUSTERS
# ============================================================================

print("📈 PASSO 5: Analisando clusters...")
print()

for cluster_id in range(best_k):
    cluster_mask = clusters == cluster_id
    cluster_data = df[cluster_mask]
    
    print(f"Cluster {cluster_id} ({len(cluster_data)} clientes):")
    print(f"  • Gasto Anual: R$ {cluster_data['gasto_anual'].mean():.2f} (±{cluster_data['gasto_anual'].std():.2f})")
    print(f"  • Frequência: {cluster_data['frequencia_compra'].mean():.1f} compras/ano")
    print()

# ============================================================================
# PASSO 6: VISUALIZAR CLUSTERS
# ============================================================================

print("📊 PASSO 6: Gerando visualizações...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfico 1: Clusters
ax1 = axes[0]
scatter = ax1.scatter(X[:, 0], X[:, 1], c=clusters, cmap='viridis', s=100, alpha=0.6, edgecolors='black')

# Centróides
centroids = scaler.inverse_transform(modelo.cluster_centers_)
ax1.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=400, 
           edgecolors='black', linewidth=2, label='Centróides')

ax1.set_xlabel('Gasto Anual (R$)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Frequência de Compra', fontsize=12, fontweight='bold')
ax1.set_title(f'K-Means Clustering (k={best_k})', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)
plt.colorbar(scatter, ax=ax1, label='Cluster')

# Gráfico 2: Método do Cotovelo
ax2 = axes[1]
ax2.plot(k_values, inertias, 'bo-', linewidth=2, markersize=8, label='Inércia')
ax2.axvline(x=best_k, color='red', linestyle='--', linewidth=2, label=f'k ótimo = {best_k}')
ax2.set_xlabel('Número de Clusters (k)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Inércia', fontsize=12, fontweight='bold')
ax2.set_title('Método do Cotovelo', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend()
ax2.set_xticks(k_values)

plt.tight_layout()
plt.savefig('kmeans_resultado.png', dpi=300, bbox_inches='tight')
print("   ✓ Gráficos salvos como 'kmeans_resultado.png'")
print()

# ============================================================================
# PASSO 7: PREDIÇÃO INTERATIVA
# ============================================================================

#Predição = estima/calcula que apartir de um padrao tem um resultado esperado
print("💬 PASSO 7: Predição Interativa")
print("   (Digite 'sair' para encerrar)")
print()

while True:
    try:
        entrada = input("Dados de um novo cliente (gasto anual, frequência) ou 'sair': ").strip()
        
        if entrada.lower() == 'sair':
            break
        
        valores = entrada.split(',')
        if len(valores) != 2:
            print("   ❌ Digite: gasto_anual,frequencia")
            continue
        
        gasto = float(valores[0])
        freq = float(valores[1])
        
        novo_cliente = np.array([[gasto, freq]])
        novo_cliente_scaled = scaler.transform(novo_cliente)
        cluster_predito = modelo.predict(novo_cliente_scaled)[0]
        
        print(f"   ✓ Cliente atribuído ao Cluster {cluster_predito}")
        print()
        
    except ValueError:
        print("   ❌ Digite números válidos!")
        continue

# ============================================================================
# RESUMO FINAL
# ============================================================================

print()
print("=" * 70)
print("✅ RESUMO DO CLUSTERING")
print("=" * 70)
print()
print(f"📚 Clientes analisados: {len(df)}")
print(f"🎯 Clusters encontrados: {best_k}")
print(f"📊 Silhueta Score: {silhouette_score(X_scaled, clusters):.3f}")
print()
print("🎓 Conclusão:")
print("   Este modelo de aprendizado NÃO supervisionado conseguiu agrupar")
print("   os clientes em segmentos baseado em comportamento de compra!")
print()
print("💡 Uso prático:")
print("   • Segmentar clientes para campanhas de marketing")
print("   • Identificar clientes com alto valor")
print("   • Personalizar ofertas por cluster")
print()
print("=" * 70)
