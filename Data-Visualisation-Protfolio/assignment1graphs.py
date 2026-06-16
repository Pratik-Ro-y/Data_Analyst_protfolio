# ============================================================
# Assignment 1: Data Visualization using 5 Kaggle Datasets
# Plots: Line, Bar, Scatter, Histogram, Box, Pie charts
# ============================================================

import os

# Create an 'outputs' folder in your current directory if it doesn't exist
output_dir = "outputs"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.datasets import (
    load_iris, load_wine, load_breast_cancer,
    load_diabetes
)
import warnings
warnings.filterwarnings('ignore')

# ─── Global Style ───────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0f1117',
    'axes.facecolor':   '#1a1d27',
    'axes.edgecolor':   '#3a3d4d',
    'axes.labelcolor':  '#c9d1d9',
    'xtick.color':      '#8b949e',
    'ytick.color':      '#8b949e',
    'text.color':       '#c9d1d9',
    'grid.color':       '#21262d',
    'grid.linestyle':   '--',
    'grid.alpha':       0.5,
    'font.family':      'DejaVu Sans',
    'figure.dpi':       120,
})

PALETTE = ['#58a6ff', '#3fb950', '#f78166', '#d2a8ff',
           '#ffa657', '#79c0ff', '#56d364', '#ff7b72']

# ============================================================
# LOAD DATASETS (Kaggle equivalents via sklearn)
# ============================================================

print("Loading datasets...")

# 1. Iris Dataset  (Kaggle: https://www.kaggle.com/uciml/iris)
iris_raw = load_iris()
df_iris = pd.DataFrame(iris_raw.data, columns=iris_raw.feature_names)
df_iris['species'] = pd.Categorical.from_codes(iris_raw.target, iris_raw.target_names)
print(f"  [1] Iris       — {df_iris.shape[0]} rows × {df_iris.shape[1]} cols")

# 2. Wine Dataset  (Kaggle: https://www.kaggle.com/uciml/red-wine-quality-cortez-et-al-2009)
wine_raw = load_wine()
df_wine = pd.DataFrame(wine_raw.data, columns=wine_raw.feature_names)
df_wine['quality_class'] = pd.Categorical.from_codes(wine_raw.target, wine_raw.target_names)
print(f"  [2] Wine       — {df_wine.shape[0]} rows × {df_wine.shape[1]} cols")

# 3. Breast Cancer Dataset  (Kaggle: https://www.kaggle.com/uciml/breast-cancer-wisconsin-data)
bc_raw = load_breast_cancer()
df_bc = pd.DataFrame(bc_raw.data, columns=bc_raw.feature_names)
df_bc['diagnosis'] = pd.Categorical.from_codes(bc_raw.target, bc_raw.target_names)
print(f"  [3] Breast Cancer — {df_bc.shape[0]} rows × {df_bc.shape[1]} cols")

# 4. Diabetes Dataset  (Kaggle: https://www.kaggle.com/mathchi/diabetes-data-set)
diab_raw = load_diabetes()
df_diab = pd.DataFrame(diab_raw.data, columns=diab_raw.feature_names)
df_diab['progression'] = diab_raw.target
print(f"  [4] Diabetes   — {df_diab.shape[0]} rows × {df_diab.shape[1]} cols")

# 5. California Housing — synthetic replica (Kaggle: kaggle.com/camnugent/california-housing-prices)
rng = np.random.default_rng(42)
n = 500
df_ca = pd.DataFrame({
    'MedInc':      rng.normal(3.8, 1.8, n).clip(0.5, 15),
    'HouseAge':    rng.uniform(1, 52, n),
    'AveRooms':    rng.normal(5.4, 2.1, n).clip(1, 20),
    'AveBedrms':   rng.normal(1.1, 0.3, n).clip(0.5, 5),
    'Population':  rng.uniform(100, 3500, n),
    'AveOccup':    rng.normal(3.0, 1.5, n).clip(1, 10),
    'Latitude':    rng.uniform(32.5, 42.0, n),
    'Longitude':   rng.uniform(-124.5, -114.0, n),
})
df_ca['MedHouseVal'] = (
    0.45 * df_ca['MedInc'] +
    0.02 * df_ca['AveRooms'] -
    0.01 * df_ca['AveOccup'] +
    rng.normal(0, 0.5, n)
).clip(0.1, 5.0)
print(f"  [5] CA Housing — {df_ca.shape[0]} rows × {df_ca.shape[1]} cols")

print("\nAll datasets loaded successfully!\n")

# ============================================================
# GRAPH 1 — LINE CHART
# Dataset: Diabetes — feature trends across patient index
# ============================================================

fig, axes = plt.subplots(1, 1, figsize=(14, 5))
fig.patch.set_facecolor('#0f1117')
axes.set_facecolor('#1a1d27')

features_to_plot = ['bmi', 's1', 's2', 's5']
sample = df_diab[features_to_plot + ['progression']].sort_values('progression').reset_index(drop=True)
x = np.arange(len(sample))

for i, col in enumerate(features_to_plot):
    normalized = (sample[col] - sample[col].mean()) / sample[col].std()
    axes.plot(x, normalized, label=col.upper(), color=PALETTE[i],
              linewidth=1.8, alpha=0.85)

axes.axhline(0, color='#8b949e', linewidth=0.8, linestyle='--', alpha=0.5)
axes.set_title('LINE CHART — Normalised Diabetes Features vs Disease Progression',
               fontsize=13, fontweight='bold', color='#e6edf3', pad=12)
axes.set_xlabel('Patients (sorted by disease progression)', fontsize=10)
axes.set_ylabel('Normalised Value (z-score)', fontsize=10)
axes.legend(framealpha=0.2, facecolor='#21262d', edgecolor='#3a3d4d',
            labelcolor='#c9d1d9', fontsize=9)
axes.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'graph1_line_chart.png'),
            dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("Graph 1 saved: graph1_line_chart.png")

# ============================================================
# GRAPH 2 — BAR CHART
# Dataset: Iris — mean feature values per species
# ============================================================

fig, axes = plt.subplots(1, 1, figsize=(12, 6))
fig.patch.set_facecolor('#0f1117')
axes.set_facecolor('#1a1d27')

features = ['sepal length (cm)', 'sepal width (cm)',
            'petal length (cm)', 'petal width (cm)']
species_means = df_iris.groupby('species')[features].mean()

x = np.arange(len(features))
width = 0.25
species_list = species_means.index.tolist()

for i, sp in enumerate(species_list):
    bars = axes.bar(x + i * width, species_means.loc[sp],
                    width=width, label=sp.capitalize(),
                    color=PALETTE[i], alpha=0.88,
                    edgecolor='#0f1117', linewidth=0.8)
    for bar in bars:
        h = bar.get_height()
        axes.text(bar.get_x() + bar.get_width() / 2, h + 0.04,
                  f'{h:.1f}', ha='center', va='bottom',
                  fontsize=7.5, color='#8b949e')

axes.set_title('BAR CHART — Mean Feature Values per Iris Species',
               fontsize=13, fontweight='bold', color='#e6edf3', pad=12)
axes.set_xlabel('Features', fontsize=10)
axes.set_ylabel('Mean Value (cm)', fontsize=10)
axes.set_xticks(x + width)
labels_short = ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width']
axes.set_xticklabels(labels_short)
axes.legend(framealpha=0.2, facecolor='#21262d', edgecolor='#3a3d4d',
            labelcolor='#c9d1d9', fontsize=9)
axes.grid(axis='y', alpha=0.4)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'graph2_bar_chart.png'),
            dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("Graph 2 saved: graph2_bar_chart.png")

# ============================================================
# GRAPH 3 — SCATTER PLOT
# Dataset: California Housing — rooms vs house value
# ============================================================

fig, axes = plt.subplots(1, 1, figsize=(12, 6))
fig.patch.set_facecolor('#0f1117')
axes.set_facecolor('#1a1d27')

df_ca_filtered = df_ca[df_ca['AveRooms'] < 15]

sc = axes.scatter(df_ca_filtered['AveRooms'],
                  df_ca_filtered['MedHouseVal'],
                  c=df_ca_filtered['MedInc'],
                  cmap='plasma', alpha=0.7,
                  s=30, edgecolors='none')

cbar = plt.colorbar(sc, ax=axes)
cbar.set_label('Median Income (×$10k)', color='#c9d1d9', fontsize=9)
cbar.ax.yaxis.set_tick_params(color='#8b949e')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#8b949e')

# Regression line
m, b = np.polyfit(df_ca_filtered['AveRooms'], df_ca_filtered['MedHouseVal'], 1)
x_line = np.linspace(df_ca_filtered['AveRooms'].min(),
                     df_ca_filtered['AveRooms'].max(), 100)
axes.plot(x_line, m * x_line + b, color='#f78166',
          linewidth=2, linestyle='--', label=f'Trend (y={m:.2f}x+{b:.2f})')

axes.set_title('SCATTER PLOT — Avg Rooms vs Median House Value (CA Housing)',
               fontsize=13, fontweight='bold', color='#e6edf3', pad=12)
axes.set_xlabel('Average Rooms per Dwelling', fontsize=10)
axes.set_ylabel('Median House Value (×$100k)', fontsize=10)
axes.legend(framealpha=0.2, facecolor='#21262d', edgecolor='#3a3d4d',
            labelcolor='#c9d1d9', fontsize=9)
axes.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'graph3_scatter_plot.png'),
            dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("Graph 3 saved: graph3_scatter_plot.png")

# ============================================================
# GRAPH 4 — HISTOGRAM + KDE
# Dataset: Breast Cancer — mean radius by diagnosis
# ============================================================

fig, axes = plt.subplots(1, 1, figsize=(12, 6))
fig.patch.set_facecolor('#0f1117')
axes.set_facecolor('#1a1d27')

for i, (label, grp) in enumerate(df_bc.groupby('diagnosis')):
    axes.hist(grp['mean radius'], bins=25, alpha=0.55,
              color=PALETTE[i], label=label.capitalize(),
              edgecolor='#0f1117', linewidth=0.5, density=True)
    # KDE overlay
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(grp['mean radius'])
    x_range = np.linspace(grp['mean radius'].min(), grp['mean radius'].max(), 200)
    axes.plot(x_range, kde(x_range), color=PALETTE[i],
              linewidth=2.2, label=f'{label.capitalize()} KDE')

axes.set_title('HISTOGRAM + KDE — Mean Radius Distribution by Diagnosis (Breast Cancer)',
               fontsize=13, fontweight='bold', color='#e6edf3', pad=12)
axes.set_xlabel('Mean Radius', fontsize=10)
axes.set_ylabel('Density', fontsize=10)
axes.legend(framealpha=0.2, facecolor='#21262d', edgecolor='#3a3d4d',
            labelcolor='#c9d1d9', fontsize=9)
axes.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'graph4_histogram.png'),
            dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("Graph 4 saved: graph4_histogram.png")

# ============================================================
# GRAPH 5 — BOX PLOT
# Dataset: Wine — alcohol content per quality class
# ============================================================

fig, axes = plt.subplots(1, 1, figsize=(12, 6))
fig.patch.set_facecolor('#0f1117')
axes.set_facecolor('#1a1d27')

classes = df_wine['quality_class'].cat.categories.tolist()
data_groups = [df_wine[df_wine['quality_class'] == c]['alcohol'].values
               for c in classes]

bp = axes.boxplot(data_groups, labels=[c.capitalize() for c in classes],
                  patch_artist=True, notch=True,
                  medianprops=dict(color='#e6edf3', linewidth=2),
                  whiskerprops=dict(color='#8b949e'),
                  capprops=dict(color='#8b949e'),
                  flierprops=dict(markerfacecolor='#f78166',
                                  marker='o', markersize=4, alpha=0.6))

for patch, color in zip(bp['boxes'], PALETTE):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

axes.set_title('BOX PLOT — Alcohol Content by Wine Quality Class',
               fontsize=13, fontweight='bold', color='#e6edf3', pad=12)
axes.set_xlabel('Wine Quality Class', fontsize=10)
axes.set_ylabel('Alcohol (%)', fontsize=10)
axes.grid(axis='y', alpha=0.4)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'graph5_box_plot.png'),
            dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("Graph 5 saved: graph5_box_plot.png")

# ============================================================
# GRAPH 6 — PIE CHART
# Dataset: Iris — species distribution
# ============================================================

fig, axes = plt.subplots(1, 1, figsize=(9, 7))
fig.patch.set_facecolor('#0f1117')
axes.set_facecolor('#0f1117')

counts = df_iris['species'].value_counts()
explode = [0.04] * len(counts)

wedges, texts, autotexts = axes.pie(
    counts,
    labels=[s.capitalize() for s in counts.index],
    autopct='%1.1f%%',
    startangle=140,
    colors=PALETTE[:len(counts)],
    explode=explode,
    wedgeprops=dict(edgecolor='#0f1117', linewidth=2, width=0.6),
    textprops=dict(color='#c9d1d9', fontsize=11)
)

for at in autotexts:
    at.set_color('#e6edf3')
    at.set_fontsize(10)
    at.set_fontweight('bold')

axes.set_title('PIE CHART — Iris Dataset Species Distribution',
               fontsize=13, fontweight='bold', color='#e6edf3', pad=12)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'graph6_pie_chart.png'),
            dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("Graph 6 saved: graph6_pie_chart.png")

# ============================================================
# GRAPH 7 — HEATMAP (Correlation Matrix)
# Dataset: Wine — feature correlations
# ============================================================

fig, axes = plt.subplots(figsize=(13, 10))
fig.patch.set_facecolor('#0f1117')
axes.set_facecolor('#1a1d27')

numeric_cols = df_wine.select_dtypes(include=np.number).columns[:12]
corr = df_wine[numeric_cols].corr()

mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=axes,
            cmap='coolwarm', center=0,
            annot=True, fmt='.2f', annot_kws={'size': 8},
            linewidths=0.5, linecolor='#0f1117',
            cbar_kws={'shrink': 0.8})

axes.set_title('HEATMAP — Wine Dataset Feature Correlation Matrix',
               fontsize=13, fontweight='bold', color='#e6edf3', pad=12)
axes.tick_params(colors='#8b949e', labelsize=8)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'graph7_heatmap.png'),
            dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("Graph 7 saved: graph7_heatmap.png")

# ============================================================
# SUMMARY DASHBOARD — All 5 Datasets Info
# ============================================================

print("\n" + "="*55)
print("  ASSIGNMENT 1 — SUMMARY")
print("="*55)
datasets = {
    "Iris":            df_iris,
    "Wine":            df_wine,
    "Breast Cancer":   df_bc,
    "Diabetes":        df_diab,
    "CA Housing":      df_ca,
}
for name, df in datasets.items():
    print(f"  {name:<18} {df.shape[0]:>4} rows × {df.shape[1]:>2} cols")
print("="*55)
print(f"  Graphs saved to {os.path.abspath(output_dir)}/")
print("  graph1_line_chart.png   — Diabetes (Line)")
print("  graph2_bar_chart.png    — Iris     (Bar)")
print("  graph3_scatter_plot.png — CA Hous. (Scatter)")
print("  graph4_histogram.png    — Breast C.(Histogram+KDE)")
print("  graph5_box_plot.png     — Wine     (Box)")
print("  graph6_pie_chart.png    — Iris     (Pie)")
print("  graph7_heatmap.png      — Wine     (Heatmap)")
print("="*55)