"""
PDCH小样本微调脚本
目标：在PDCH上微调CMDC预训练模型，提升跨域性能
"""
import torch
import torch.nn as nn
import yaml
import argparse
from pathlib import Path
from tqdm import tqdm
from models.fusion_model import LateFusionModel
from utils.data import make_loader
from utils.metrics import classification_metrics
import numpy as np

def freeze_backbone(model):
    """冻结特征提取器，只训练分类相关的参数"""
    print("冻结特征提取器...")
    
    # 冻结audio encoder
    if hasattr(model, 'audio') and model.audio is not None:
        for param in model.audio.encoder.parameters():
            param.requires_grad = False
        print("  ✓ audio encoder frozen")
    
    # 冻结text encoder
    if hasattr(model, 'text') and model.text is not None:
        for param in model.text.encoder.parameters():
            param.requires_grad = False
        print("  ✓ text encoder frozen")
    
    # 可训练参数统计
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"可训练参数: {trainable:,} / {total:,} ({trainable/total*100:.2f}%)")

def train_epoch(model, loader, optimizer, criterion, device, cfg):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    pbar = tqdm(loader, desc="Train")
    
    for batch_idx, batch in enumerate(pbar):
        # 移动到设备
        for k in batch:
            if isinstance(batch[k], torch.Tensor):
                batch[k] = batch[k].to(device)
        
        # 前向传播
        optimizer.zero_grad()
        logits, _ = model(batch, train_mode=False)
        
        # 计算损失
        loss = criterion(logits, batch['labels'])
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        if cfg['training'].get('grad_clip', 0) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['training']['grad_clip'])
        
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / len(loader)

def evaluate(model, loader, device, cfg):
    """评估模型"""
    model.eval()
    all_labels = []
    all_scores = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval"):
            # 移动到设备
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)
            
            # 前向传播
            logits, _ = model(batch, train_mode=False)
            
            if cfg['task'] == "binary":
                prob = torch.softmax(logits, dim=-1)[:, 1]
                all_scores.extend(prob.cpu().numpy().tolist())
            else:
                pred = logits.squeeze(-1)
                all_scores.extend(pred.cpu().numpy().tolist())
            
            all_labels.extend(batch['labels'].cpu().numpy().tolist())
    
    # 计算指标
    metrics = classification_metrics(
        np.array(all_labels),
        np.array(all_scores),
        cfg['evaluation']['threshold']
    )
    
    return metrics

def main():
    parser = argparse.ArgumentParser(description='PDCH小样本微调')
    parser.add_argument("--cmdc_checkpoint", required=True, help="CMDC预训练模型checkpoint")
    parser.add_argument("--pdch_config", required=True, help="PDCH数据集配置文件")
    parser.add_argument("--output_dir", default="outputs_pdch_finetune", help="输出目录")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--lr", type=float, default=1e-6, help="学习率")
    parser.add_argument("--batch_size", type=int, default=4, help="batch size")
    parser.add_argument("--freeze_backbone", action='store_true', help="是否冻结backbone（推荐）")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪")
    args = parser.parse_args()
    
    print("=" * 60)
    print("PDCH小样本微调")
    print("=" * 60)
    print(f"CMDC checkpoint: {args.cmdc_checkpoint}")
    print(f"PDCH config: {args.pdch_config}")
    print(f"Output dir: {args.output_dir}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}")
    print(f"Batch size: {args.batch_size}")
    print(f"Freeze backbone: {args.freeze_backbone}")
    print("=" * 60)
    
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    
    # 加载配置
    with open(args.pdch_config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    
    # 调整训练参数
    cfg['training']['batch_size'] = args.batch_size
    cfg['training']['num_epochs'] = args.epochs
    cfg['training']['lr'] = args.lr
    cfg['training']['grad_clip'] = args.grad_clip
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载预训练模型
    print("加载CMDC预训练模型...")
    checkpoint = torch.load(args.cmdc_checkpoint, map_location='cpu')
    model = LateFusionModel(cfg)
    model.load_state_dict(checkpoint['model'])
    model.to(device)
    print("✓ 模型加载完成\n")
    
    # 冻结backbone（如果需要）
    if args.freeze_backbone:
        freeze_backbone(model)
        print()
    
    # 准备数据
    print("准备PDCH数据集...")
    train_loader = make_loader(cfg['data']['manifest_csv'], 'train', cfg, shuffle=True)
    val_loader = make_loader(cfg['data']['manifest_csv'], 'val', cfg, shuffle=False)
    print(f"  Train samples: {len(train_loader.dataset)}")
    print(f"  Val samples: {len(val_loader.dataset)}\n")
    
    # 优化器和损失函数
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=cfg['training'].get('weight_decay', 0.01)
    )
    
    if cfg['task'] == "binary":
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()
    
    # 训练循环
    print("开始训练...\n")
    best_val_f1 = 0
    
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*60}")
        
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, cfg)
        print(f"\nTrain Loss: {train_loss:.4f}")
        
        # 验证
        val_metrics = evaluate(model, val_loader, device, cfg)
        print(f"\nVal Metrics:")
        for k, v in val_metrics.items():
            print(f"  {k}: {v:.4f}")
        
        # 保存最佳模型
        val_f1 = val_metrics.get('f1_macro', 0)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_path = output_dir / f"best_epoch{epoch}_f1{val_f1:.4f}.ckpt"
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'val_metrics': val_metrics,
                'config': cfg
            }, best_path)
            print(f"\n✓ 保存最佳模型: {best_path}")
    
    # 最终评估（在test集上）
    print(f"\n{'='*60}")
    print("最终评估 (Test Set)")
    print(f"{'='*60}")
    
    test_loader = make_loader(cfg['data']['manifest_csv'], 'test', cfg, shuffle=False)
    test_metrics = evaluate(model, test_loader, device, cfg)
    
    print(f"\nTest Metrics:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # 保存最终模型和结果
    final_path = output_dir / "final_model.ckpt"
    torch.save({
        'model': model.state_dict(),
        'test_metrics': test_metrics,
        'config': cfg
    }, final_path)
    
    # 保存指标
    import json
    with open(output_dir / "results.json", 'w', encoding='utf-8') as f:
        json.dump({
            'test_metrics': {k: float(v) for k, v in test_metrics.items()},
            'config': cfg
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ 最终模型已保存: {final_path}")
    print(f"✓ 结果已保存: {output_dir / 'results.json'}")
    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()

