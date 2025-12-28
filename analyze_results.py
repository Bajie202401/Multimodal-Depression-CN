import re
import numpy as np
import json

# 读取所有结果
results = []
for i in range(1, 6):
    try:
        with open(f'outputs/results_run_{i}.txt', 'r') as f:
            content = f.read()
            # 提取字典部分
            match = re.search(r'\{.*\}', content)
            if match:
                result_dict = eval(match.group())
                results.append(result_dict)
                print(f"Run {i}: ✓")
    except Exception as e:
        print(f"Run {i}: ✗ ({e})")

if not results:
    print("没有找到有效结果")
    exit()

print(f"\n成功加载 {len(results)} 次运行的结果\n")

# 计算统计
metrics = ['accuracy', 'f1_macro', 'f1_weighted', 'auroc', 'pr_auc', 'precision', 'recall']

print("=" * 70)
print(" " * 20 + "5 次训练结果汇总")
print("=" * 70)
print()

statistics = {}
for metric in metrics:
    values = [r[metric] for r in results]
    mean = np.mean(values)
    std = np.std(values)
    min_val = np.min(values)
    max_val = np.max(values)
    
    statistics[metric] = {
        'mean': float(mean),
        'std': float(std),
        'min': float(min_val),
        'max': float(max_val),
        'values': [float(v) for v in values]
    }
    
    print(f"{metric:15} : {mean*100:6.2f}% ± {std*100:5.2f}%  "
          f"[{min_val*100:6.2f}% - {max_val*100:6.2f}%]")

# 详细结果表格
print("\n" + "=" * 70)
print("详细结果对比")
print("=" * 70)
print()
print(f"{'Run':<6}", end="")
for metric in metrics:
    print(f"{metric:<12}", end="")
print()
print("-" * 70)

for i, result in enumerate(results, 1):
    print(f"Run {i:<3}", end="")
    for metric in metrics:
        print(f"{result[metric]*100:11.2f}%", end="")
    print()

print("-" * 70)
print(f"{'Mean':<6}", end="")
for metric in metrics:
    print(f"{statistics[metric]['mean']*100:11.2f}%", end="")
print()
print(f"{'Std':<6}", end="")
for metric in metrics:
    print(f"±{statistics[metric]['std']*100:10.2f}%", end="")
print()
print()

# 保存统计结果
with open('outputs/statistics_summary.json', 'w') as f:
    json.dump(statistics, f, indent=2)

print("✓ 统计结果已保存到: outputs/statistics_summary.json")

# 生成 LaTeX 表格（用于论文）
print("\n" + "=" * 70)
print("LaTeX 表格（复制到论文中）")
print("=" * 70)
print()
print("\\begin{table}[h]")
print("\\centering")
print("\\caption{5-fold Training Results on CMDC Dataset}")
print("\\begin{tabular}{lcccc}")
print("\\hline")
print("Metric & Mean (\\%) & Std (\\%) & Min (\\%) & Max (\\%) \\\\")
print("\\hline")
for metric in ['accuracy', 'f1_macro', 'auroc', 'precision', 'recall']:
    s = statistics[metric]
    metric_name = metric.replace('_', '\\_')
    print(f"{metric_name} & {s['mean']*100:.2f} & {s['std']*100:.2f} & "
          f"{s['min']*100:.2f} & {s['max']*100:.2f} \\\\")
print("\\hline")
print("\\end{tabular}")
print("\\end{table}")
print()
