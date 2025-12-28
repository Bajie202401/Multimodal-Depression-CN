"""
生成期刊论文级别的图表
所有图表使用学术论文标准格式，适合直接插入论文
"""

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import json
import os
from pathlib import Path

# 设置期刊论文级别的图表样式
plt.style.use('seaborn-v0_8-paper')
matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'axes.linewidth': 1.0,
    'grid.linewidth': 0.5,
    'lines.linewidth': 2.0,
    'patch.linewidth': 0.5,
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# 期刊论文配色方案（适合黑白打印）
COLORS = {
    'primary': '#2C3E50',      # 深蓝灰
    'secondary': '#34495E',    # 中蓝灰
    'accent1': '#E74C3C',      # 红色
    'accent2': '#3498DB',      # 蓝色
    'accent3': '#27AE60',      # 绿色
    'text': '#1A1A1A',         # 深黑
    'grid': '#CCCCCC',         # 浅灰
}

# 创建输出目录
output_dir = Path('outputs/paper_figures')
output_dir.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("生成期刊论文图表")
print("=" * 60)

# ============================================================================
# 图1: CMDC域内实验结果（5次实验的统计结果）
# ============================================================================
print("\n[1/6] 生成图1: CMDC域内实验结果...")

# 从statistics_summary.json读取数据
with open('outputs/statistics_summary.json', 'r') as f:
    stats_data = json.load(f)

metrics = ['accuracy', 'f1_macro', 'auroc', 'precision', 'recall']
metric_labels = ['Accuracy', 'F1-Score', 'AUROC', 'Precision', 'Recall']
means = [stats_data[m]['mean'] * 100 for m in metrics]
stds = [stats_data[m]['std'] * 100 for m in metrics]

fig, ax = plt.subplots(figsize=(8, 5))
x_pos = np.arange(len(metric_labels))
bars = ax.bar(x_pos, means, yerr=stds, capsize=5, 
              color=COLORS['primary'], alpha=0.8, 
              edgecolor='black', linewidth=1.2, 
              error_kw={'elinewidth': 1.5, 'capthick': 1.5})

# 添加数值标签
for i, (mean, std) in enumerate(zip(means, stds)):
    ax.text(i, mean + std + 0.5, f'{mean:.2f}±{std:.2f}%', 
            ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
ax.set_title('In-Domain Performance on CMDC Dataset\n(5 Independent Runs)', 
             fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x_pos)
ax.set_xticklabels(metric_labels, rotation=0)
ax.set_ylim([95, 101])
ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(output_dir / 'figure1_cmdc_indomain.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'figure1_cmdc_indomain.pdf', bbox_inches='tight')
print(f"  ✓ 保存: {output_dir / 'figure1_cmdc_indomain.png'}")

# ============================================================================
# 图2: 消融实验结果对比
# ============================================================================
print("\n[2/6] 生成图2: 消融实验结果对比...")

with open('ablation_results.json', 'r') as f:
    ablation_data = json.load(f)

models = ['Text-only', 'Audio-only', 'Fusion']
model_colors = [COLORS['accent1'], COLORS['accent2'], COLORS['accent3']]

metrics_ablation = ['accuracy', 'f1_macro', 'auroc', 'precision', 'recall']
metric_labels_ablation = ['Accuracy', 'F1-Score', 'AUROC', 'Precision', 'Recall']

# 提取数据
data_matrix = np.array([
    [ablation_data['Text-only'][m] * 100 for m in metrics_ablation],
    [ablation_data['Audio-only'][m] * 100 for m in metrics_ablation],
    [ablation_data['Fusion'][m] * 100 for m in metrics_ablation]
])

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(metric_labels_ablation))
width = 0.25

for i, (model, color) in enumerate(zip(models, model_colors)):
    offset = (i - 1) * width
    bars = ax.bar(x + offset, data_matrix[i], width, 
                  label=model, color=color, alpha=0.85,
                  edgecolor='black', linewidth=1.0)
    # 添加数值标签
    for j, val in enumerate(data_matrix[i]):
        ax.text(x[j] + offset, val + 1, f'{val:.2f}%', 
                ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
ax.set_title('Ablation Study: Performance Comparison Across Modalities', 
             fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(metric_labels_ablation)
ax.legend(loc='upper left', frameon=True, fancybox=True, shadow=True)
ax.set_ylim([60, 105])
ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(output_dir / 'figure2_ablation_study.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'figure2_ablation_study.pdf', bbox_inches='tight')
print(f"  ✓ 保存: {output_dir / 'figure2_ablation_study.png'}")

# ============================================================================
# 图3: K折交叉验证结果
# ============================================================================
print("\n[3/6] 生成图3: K折交叉验证结果...")

with open('outputs/kfold/kfold_summary.json', 'r') as f:
    kfold_data = json.load(f)

modalities = ['audio', 'text', 'fusion']
modality_labels = ['Audio-only', 'Text-only', 'Fusion']
modality_colors = [COLORS['accent2'], COLORS['accent1'], COLORS['accent3']]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

for idx, (modality, label, color) in enumerate(zip(modalities, modality_labels, modality_colors)):
    ax = axes[idx]
    data = kfold_data[modality]
    
    metrics_kfold = ['accuracy', 'f1_macro', 'auroc']
    metric_labels_kfold = ['Accuracy', 'F1-Score', 'AUROC']
    
    means = [data[m]['mean'] * 100 for m in metrics_kfold]
    stds = [data[m]['std'] * 100 for m in metrics_kfold]
    
    x_pos = np.arange(len(metric_labels_kfold))
    bars = ax.bar(x_pos, means, yerr=stds, capsize=4,
                  color=color, alpha=0.8, edgecolor='black', 
                  linewidth=1.0, error_kw={'elinewidth': 1.2, 'capthick': 1.2})
    
    # 添加数值标签
    for i, (mean, std) in enumerate(zip(means, stds)):
        ax.text(i, mean + std + 1, f'{mean:.2f}±{std:.2f}%', 
                ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    ax.set_ylabel('Score (%)', fontsize=11, fontweight='bold')
    ax.set_title(f'{label}\n(5-Fold CV)', fontsize=12, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(metric_labels_kfold, rotation=0)
    ax.set_ylim([75, 100])
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
    ax.set_axisbelow(True)

plt.suptitle('K-Fold Cross-Validation Results', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(output_dir / 'figure3_kfold_cv.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'figure3_kfold_cv.pdf', bbox_inches='tight')
print(f"  ✓ 保存: {output_dir / 'figure3_kfold_cv.png'}")

# ============================================================================
# 图4: 跨域泛化结果对比
# ============================================================================
print("\n[4/6] 生成图4: 跨域泛化结果对比...")

# CMDC域内结果（从statistics_summary.json）
cmdc_metrics = {
    'accuracy': stats_data['accuracy']['mean'] * 100,
    'f1_macro': stats_data['f1_macro']['mean'] * 100,
    'auroc': stats_data['auroc']['mean'] * 100,
}

# EATD跨域结果（从EXPERIMENT_SNAPSHOT_EATD.json）
with open('EXPERIMENT_SNAPSHOT_EATD.json', 'r') as f:
    eatd_data = json.load(f)
eatd_metrics = {
    'accuracy': eatd_data['metrics']['test_metrics']['accuracy'] * 100,
    'f1_macro': eatd_data['metrics']['test_metrics']['f1_macro'] * 100,
    'auroc': eatd_data['metrics']['test_metrics']['auroc'] * 100,
}

# PDCH跨域结果（从EXPERIMENT_SNAPSHOT_PDCH.json）
with open('EXPERIMENT_SNAPSHOT_PDCH.json', 'r') as f:
    pdch_data = json.load(f)
pdch_zeroshot = {
    'accuracy': 29.17,  # 从pdch_cross_domain_results.txt
    'f1_macro': 25.95,
    'auroc': 57.41,
}
pdch_finetuned = {
    'accuracy': pdch_data['metrics']['test_metrics']['accuracy'] * 100,
    'f1_macro': pdch_data['metrics']['test_metrics']['f1_macro'] * 100,
    'auroc': pdch_data['metrics']['test_metrics']['auroc'] * 100,
}

fig, ax = plt.subplots(figsize=(10, 6))

metrics_cross = ['accuracy', 'f1_macro', 'auroc']
metric_labels_cross = ['Accuracy', 'F1-Score', 'AUROC']
x = np.arange(len(metric_labels_cross))
width = 0.2

# 数据
cmdc_values = [cmdc_metrics[m] for m in metrics_cross]
eatd_values = [eatd_metrics[m] for m in metrics_cross]
pdch_zs_values = [pdch_zeroshot[m] for m in metrics_cross]
pdch_ft_values = [pdch_finetuned[m] for m in metrics_cross]

# 绘制柱状图
bars1 = ax.bar(x - 1.5*width, cmdc_values, width, label='CMDC (In-domain)', 
               color=COLORS['primary'], alpha=0.9, edgecolor='black', linewidth=1.0)
bars2 = ax.bar(x - 0.5*width, eatd_values, width, label='EATD (Zero-shot)', 
               color=COLORS['accent1'], alpha=0.9, edgecolor='black', linewidth=1.0)
bars3 = ax.bar(x + 0.5*width, pdch_zs_values, width, label='PDCH (Zero-shot)', 
               color=COLORS['accent2'], alpha=0.9, edgecolor='black', linewidth=1.0)
bars4 = ax.bar(x + 1.5*width, pdch_ft_values, width, label='PDCH (Fine-tuned)', 
               color=COLORS['accent3'], alpha=0.9, edgecolor='black', linewidth=1.0)

# 添加数值标签
for bars in [bars1, bars2, bars3, bars4]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.2f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
ax.set_title('Cross-Domain Generalization Performance', 
             fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(metric_labels_cross)
ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
ax.set_ylim([0, 105])
ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(output_dir / 'figure4_cross_domain.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'figure4_cross_domain.pdf', bbox_inches='tight')
print(f"  ✓ 保存: {output_dir / 'figure4_cross_domain.png'}")

# ============================================================================
# 图5: 性能提升对比（融合 vs 单模态）
# ============================================================================
print("\n[5/6] 生成图5: 性能提升对比...")

# 计算融合相对于单模态的提升
audio_metrics = [ablation_data['Audio-only'][m] * 100 for m in metrics_ablation]
text_metrics = [ablation_data['Text-only'][m] * 100 for m in metrics_ablation]
fusion_metrics = [ablation_data['Fusion'][m] * 100 for m in metrics_ablation]

improvement_vs_audio = [f - a for f, a in zip(fusion_metrics, audio_metrics)]
improvement_vs_text = [f - t for f, t in zip(fusion_metrics, text_metrics)]

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(metric_labels_ablation))
width = 0.35

bars1 = ax.bar(x - width/2, improvement_vs_audio, width, 
               label='Fusion vs Audio-only', color=COLORS['accent2'], 
               alpha=0.85, edgecolor='black', linewidth=1.0)
bars2 = ax.bar(x + width/2, improvement_vs_text, width, 
               label='Fusion vs Text-only', color=COLORS['accent1'], 
               alpha=0.85, edgecolor='black', linewidth=1.0)

# 添加数值标签
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.3,
                    f'+{height:.2f}%', ha='center', va='bottom', 
                    fontsize=9, fontweight='bold')
        else:
            ax.text(bar.get_x() + bar.get_width()/2., height - 0.5,
                    f'{height:.2f}%', ha='center', va='top', 
                    fontsize=9, fontweight='bold')

ax.set_ylabel('Improvement (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
ax.set_title('Performance Improvement: Multimodal Fusion vs Single Modalities', 
             fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(metric_labels_ablation)
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax.legend(loc='upper left', frameon=True, fancybox=True, shadow=True)
ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(output_dir / 'figure5_improvement.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'figure5_improvement.pdf', bbox_inches='tight')
print(f"  ✓ 保存: {output_dir / 'figure5_improvement.png'}")

# ============================================================================
# 图6: 综合性能对比（所有实验的汇总）
# ============================================================================
print("\n[6/6] 生成图6: 综合性能对比...")

fig, ax = plt.subplots(figsize=(12, 6))

# 准备数据
experiments = [
    'CMDC\n(In-domain)',
    'Audio-only\n(Ablation)',
    'Text-only\n(Ablation)',
    'Fusion\n(Ablation)',
    'EATD\n(Cross-domain)',
    'PDCH\n(Zero-shot)',
    'PDCH\n(Fine-tuned)'
]

accuracies = [
    stats_data['accuracy']['mean'] * 100,
    ablation_data['Audio-only']['accuracy'] * 100,
    ablation_data['Text-only']['accuracy'] * 100,
    ablation_data['Fusion']['accuracy'] * 100,
    eatd_metrics['accuracy'],
    pdch_zeroshot['accuracy'],
    pdch_finetuned['accuracy']
]

f1_scores = [
    stats_data['f1_macro']['mean'] * 100,
    ablation_data['Audio-only']['f1_macro'] * 100,
    ablation_data['Text-only']['f1_macro'] * 100,
    ablation_data['Fusion']['f1_macro'] * 100,
    eatd_metrics['f1_macro'],
    pdch_zeroshot['f1_macro'],
    pdch_finetuned['f1_macro']
]

x = np.arange(len(experiments))
width = 0.35

bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', 
               color=COLORS['primary'], alpha=0.85, edgecolor='black', linewidth=1.0)
bars2 = ax.bar(x + width/2, f1_scores, width, label='F1-Score', 
               color=COLORS['accent2'], alpha=0.85, edgecolor='black', linewidth=1.0)

# 添加数值标签
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom', 
                fontsize=7, fontweight='bold', rotation=90)

ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Experiments', fontsize=12, fontweight='bold')
ax.set_title('Comprehensive Performance Comparison Across All Experiments', 
             fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(experiments, rotation=0, ha='center')
ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
ax.set_ylim([0, 105])
ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(output_dir / 'figure6_comprehensive.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'figure6_comprehensive.pdf', bbox_inches='tight')
print(f"  ✓ 保存: {output_dir / 'figure6_comprehensive.png'}")

# ============================================================================
# 生成汇总信息
# ============================================================================
print("\n" + "=" * 60)
print("所有图表生成完成！")
print("=" * 60)
print(f"\n输出目录: {output_dir.absolute()}")
print("\n生成的图表文件:")
for i, fig_name in enumerate([
    'figure1_cmdc_indomain',
    'figure2_ablation_study',
    'figure3_kfold_cv',
    'figure4_cross_domain',
    'figure5_improvement',
    'figure6_comprehensive'
], 1):
    print(f"  图{i}: {fig_name}.png (和 .pdf)")
print("\n所有图表均为300 DPI，适合期刊论文使用。")
print("PDF格式适合LaTeX文档直接插入。")
print("=" * 60)










