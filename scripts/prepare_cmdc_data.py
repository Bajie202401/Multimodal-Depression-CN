"""
CMDC 数据集预处理脚本
将 Chinese Multimodal Depression Corpus 转换为项目需要的 manifest.csv 格式
"""
import os
import csv
import glob
import argparse
from pathlib import Path
import random

def read_text_file(txt_path):
    """读取文本文件"""
    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        return text
    except Exception as e:
        print(f"警告: 无法读取 {txt_path}: {e}")
        return ""

def process_cmdc_dataset(cmdc_root, output_csv, train_ratio=0.7, val_ratio=0.15, seed=42):
    """
    处理 CMDC 数据集
    
    Args:
        cmdc_root: CMDC 数据集根目录
        output_csv: 输出的 manifest.csv 路径
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        seed: 随机种子
    """
    random.seed(seed)
    
    # 收集所有受试者文件夹
    all_parts = sorted(glob.glob(os.path.join(cmdc_root, "part*")))
    
    # 数据统计
    hc_subjects = []  # 健康对照组
    mdd_subjects = []  # 抑郁症患者
    
    print(f"扫描数据集: {cmdc_root}")
    
    for part_dir in all_parts:
        # 获取该 part 下的所有受试者文件夹
        subjects = sorted([d for d in glob.glob(os.path.join(part_dir, "*")) 
                          if os.path.isdir(d)])
        
        for subject_dir in subjects:
            subject_id = os.path.basename(subject_dir)
            
            # 根据 ID 前缀判断类别
            if subject_id.startswith("HC"):
                hc_subjects.append(subject_dir)
            elif subject_id.startswith("MDD"):
                mdd_subjects.append(subject_dir)
    
    print(f"找到健康对照组 (HC): {len(hc_subjects)} 名")
    print(f"找到抑郁症患者 (MDD): {len(mdd_subjects)} 名")
    
    # 对每个类别进行划分
    def split_subjects(subjects, train_r, val_r):
        random.shuffle(subjects)
        n_train = int(len(subjects) * train_r)
        n_val = int(len(subjects) * val_r)
        return {
            'train': subjects[:n_train],
            'val': subjects[n_train:n_train+n_val],
            'test': subjects[n_train+n_val:]
        }
    
    hc_split = split_subjects(hc_subjects, train_ratio, val_ratio)
    mdd_split = split_subjects(mdd_subjects, train_ratio, val_ratio)
    
    print(f"\n数据划分:")
    print(f"  训练集: HC={len(hc_split['train'])}, MDD={len(mdd_split['train'])}")
    print(f"  验证集: HC={len(hc_split['val'])}, MDD={len(mdd_split['val'])}")
    print(f"  测试集: HC={len(hc_split['test'])}, MDD={len(mdd_split['test'])}")
    
    # 收集所有样本
    rows = [["audio_path", "text", "label", "split", "speaker"]]
    
    def collect_samples(subject_dirs, label, split_name):
        count = 0
        for subject_dir in subject_dirs:
            subject_id = os.path.basename(subject_dir)
            
            # 获取该受试者的所有音频文件
            wav_files = sorted(glob.glob(os.path.join(subject_dir, "Q*.wav")))
            
            for wav_path in wav_files:
                # 获取对应的文本文件
                txt_path = wav_path.replace(".wav", ".txt")
                
                if not os.path.exists(txt_path):
                    print(f"警告: 文本文件不存在 {txt_path}")
                    continue
                
                # 读取文本
                text = read_text_file(txt_path)
                
                # 添加到数据行
                rows.append([
                    os.path.abspath(wav_path),
                    text,
                    label,
                    split_name,
                    subject_id
                ])
                count += 1
        
        return count
    
    print("\n收集样本...")
    
    # 收集所有样本
    for split_name in ['train', 'val', 'test']:
        hc_count = collect_samples(hc_split[split_name], 0, split_name)
        mdd_count = collect_samples(mdd_split[split_name], 1, split_name)
        print(f"  {split_name}: {hc_count + mdd_count} 样本 (HC={hc_count}, MDD={mdd_count})")
    
    # 写入 CSV
    os.makedirs(os.path.dirname(output_csv) or '.', exist_ok=True)
    with open(output_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    
    print(f"\n[SUCCESS] 成功生成 manifest 文件: {output_csv}")
    print(f"   总样本数: {len(rows) - 1}")
    
    return output_csv

def main():
    parser = argparse.ArgumentParser(description="CMDC 数据集预处理")
    parser.add_argument(
        "--cmdc_root", 
        type=str, 
        default="/root/autodl-tmp/Chinese Multimodal Depression Corpus",
        help="CMDC 数据集根目录"
    )
    parser.add_argument(
        "--output_csv", 
        type=str, 
        default="data/cmdc_manifest.csv",
        help="输出的 manifest.csv 路径"
    )
    parser.add_argument(
        "--train_ratio", 
        type=float, 
        default=0.7,
        help="训练集比例"
    )
    parser.add_argument(
        "--val_ratio", 
        type=float, 
        default=0.15,
        help="验证集比例"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42,
        help="随机种子"
    )
    
    args = parser.parse_args()
    
    # 检查数据集路径
    if not os.path.exists(args.cmdc_root):
        print(f"[ERROR] CMDC 数据集路径不存在: {args.cmdc_root}")
        return
    
    # 处理数据集
    process_cmdc_dataset(
        cmdc_root=args.cmdc_root,
        output_csv=args.output_csv,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed
    )

if __name__ == "__main__":
    main()
