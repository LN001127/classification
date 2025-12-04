import re
import os

import sys
import yaml
import warnings
import argparse
import pickle
import pandas as pd
import os.path as osp
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn import functional as F

from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek

from tqdm import tqdm
from colorama import init, Fore, Style
from collections import Counter
from pathlib import Path
from datetime import datetime
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, balanced_accuracy_score
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from get_classification_update import load_classification_data


warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

init(autoreset=True)

TQDM_BAR_FORMAT = f'{{l_bar}}{Fore.CYAN}{{bar}}{Style.RESET_ALL}{{r_bar}}'


class Logger(object):

    def __init__(self, filename='default.log', stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, 'w',encoding='utf-8')
        self.ansi_escape = re.compile(r'\x1b\[[0-9;]*m')

    def write(self, message):
        self.terminal.write(message)
        cleaned_message = self.ansi_escape.sub('', message)
        self.log.write(cleaned_message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def __getattr__(self, attr):
        return getattr(self.terminal, attr)


def analyze_class_distribution(labels, title='Class Distribution', class_mapping=None):
    label_counts = Counter(labels)
    print(f'\n{title}:')

    total_samples = len(labels)
    for label, count in sorted(label_counts.items()):
        percentage = (count / total_samples) * 100
        if class_mapping:
            class_name = class_mapping.get(label, f'Unknown_{label}')
        else:
            class_name = f'Class_{label}'
        print(Fore.LIGHTYELLOW_EX + f'  Class {label} ({class_name}): {count} samples ({percentage:.2f}%)' + Style.RESET_ALL)

    max_count = max(label_counts.values())
    min_count = min(label_counts.values())
    imbalance_ratio = max_count / min_count
    print(f'Imbalance ratio: {imbalance_ratio:.2f}:1 (max/min)')

    return label_counts


class PointBasedDataset(Dataset):
    """Point-based 数据集类，处理trk和det点云数据"""
    def __init__(self, features, labels, max_det_points=100):
        """
        Args:
            features: list of dict, 每个dict包含 'trk_window' 和 'det_window'
            labels: list of labels
            max_det_points: 每帧最大det点数量，用于padding
        """
        self.features = features
        self.labels = torch.LongTensor(labels)
        self.max_det_points = max_det_points
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        feature_dict = self.features[idx]
        
        # trk_window: (8, 16) -> (8, 16)
        trk_window = torch.FloatTensor(feature_dict['trk_window'])
        
        # det_window: list of arrays -> padded tensor
        det_window_list = feature_dict['det_window']
        det_frames = []
        det_masks = [] 
        
        for det_frame in det_window_list:
            num_points = det_frame.shape[0]
            if num_points > self.max_det_points:
                # 如果点数超过最大值，随机采样
                indices = np.random.choice(num_points, self.max_det_points, replace=False)
                det_frame = det_frame[indices]
                num_points = self.max_det_points
            
            # Padding到max_det_points
            if num_points < self.max_det_points:
                padding = np.zeros((self.max_det_points - num_points, det_frame.shape[1]), dtype=np.float32)
                det_frame = np.vstack([det_frame, padding])
            
            # 创建mask
            mask = np.zeros(self.max_det_points, dtype=np.float32)
            mask[:num_points] = 1.0
            
            det_frames.append(torch.FloatTensor(det_frame))
            det_masks.append(torch.FloatTensor(mask))
        
        # Stack: (8, max_det_points, 15)
        det_window = torch.stack(det_frames, dim=0)
        det_mask = torch.stack(det_masks, dim=0)  # (8, max_det_points)
        
        return {
            'trk_window': trk_window,  # (8, 16)
            'det_window': det_window,  # (8, max_det_points, 15)
            'det_mask': det_mask,  # (8, max_det_points)
            'label': self.labels[idx]
        }


class PointNetBlock(nn.Module):
    """PointNet 基础块：MLP + BatchNorm + ReLU"""
    def __init__(self, in_dim, out_dim, use_bn=True):
        super(PointNetBlock, self).__init__()
        layers = [nn.Linear(in_dim,out_dim)]
        if use_bn:
            layers.append(nn.BatchNorm1d(out_dim))
        layers.append(nn.ReLU())
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, x):
        # x: (B, N, C) -> (B*N, C) -> (B*N, C') -> (B, N, C')
        B, N, C = x.shape
        x = x.view(B * N, C)
        x = self.mlp(x)
        x = x.view(B, N, -1)
        return x


class PointNetClassifier(nn.Module):
    """
    基于 PointNet 架构的分类模型
    处理trk和det点云数据
    """
    def __init__(self, trk_feature_dim=16, det_feature_dim=15, num_classes=9, 
                 trk_embed_dim=64, det_embed_dim=64, max_det_points=100, dropout=0.3):
        super(PointNetClassifier, self).__init__()
        
        self.max_det_points = max_det_points
        
        # TRK特征提取（8个固定点）
        self.trk_pointnet = nn.Sequential(
            PointNetBlock(trk_feature_dim, 64),
            PointNetBlock(64, 128),
            PointNetBlock(128, trk_embed_dim)
        )
        
        # DET特征提取（每帧可变数量的点）
        self.det_pointnet = nn.Sequential(
            PointNetBlock(det_feature_dim, 64),
            PointNetBlock(64, 128),
            PointNetBlock(128, det_embed_dim)
        )
        
        # 全局特征聚合（使用max pooling作为对称函数）
        # TRK: (8, trk_embed_dim) -> (trk_embed_dim,)
        # DET: (8, max_det_points, det_embed_dim) -> (8, det_embed_dim) -> (det_embed_dim,)
        
        # 融合层
        fusion_dim = trk_embed_dim + det_embed_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, trk_window, det_window, det_mask):
        """
        Args:
            trk_window: (B, 8, 16) - 8帧的trk特征
            det_window: (B, 8, max_det_points, 15) - 8帧的det特征
            det_mask: (B, 8, max_det_points) - det点有效性mask
        Returns:
            logits: (B, num_classes)
        """
        B = trk_window.shape[0]
        
        # 处理TRK点云
        # trk_window: (B, 8, 16) -> (B, 8, trk_embed_dim)
        trk_features = self.trk_pointnet(trk_window)
        # Max pooling: (B, 8, trk_embed_dim) -> (B, trk_embed_dim)
        trk_global = torch.max(trk_features, dim=1)[0]
        
        # 处理DET点云
        # det_window: (B, 8, max_det_points, 15) -> (B, 8, max_det_points, det_embed_dim)
        det_features = self.det_pointnet(det_window.view(B * 8, self.max_det_points, -1))
        det_features = det_features.view(B, 8, self.max_det_points, -1)
        
        # 应用mask并聚合每帧的det特征
        # det_mask: (B, 8, max_det_points) -> (B, 8, max_det_points, 1)
        det_mask_expanded = det_mask.unsqueeze(-1)
        det_features_masked = det_features * det_mask_expanded
        
        # Max pooling per frame: (B, 8, max_det_points, det_embed_dim) -> (B, 8, det_embed_dim)
        det_frame_features = torch.max(det_features_masked, dim=2)[0]
        
        # Max pooling across frames: (B, 8, det_embed_dim) -> (B, det_embed_dim)
        det_global = torch.max(det_frame_features, dim=1)[0]
        
        # 融合TRK和DET特征
        # (B, trk_embed_dim) + (B, det_embed_dim) -> (B, fusion_dim)
        fused_features = torch.cat([trk_global, det_global], dim=1)
        
        # 融合层
        fused = self.fusion(fused_features)
        
        # 分类
        logits = self.classifier(fused)
        
        return logits


def apply_smote_tomek_sampling(X_train, y_train, strategy='auto', random_state=219, class_mapping=None):
    """
    应用 SMOTE + TomekLinks 数据增强
    """
    print('\n' + '=' * 80)
    print('[Applying SMOTE + TomekLinks augmentation]')
    
    before_counts = Counter(y_train)
    if class_mapping:
        before_counts_named = {class_mapping.get(k, k): v for k, v in before_counts.items()}
    else:
        before_counts_named = before_counts
    print(f'Before augmentation: {before_counts_named}')
    print(f'Total samples before: {len(y_train)}')

    # 使用 SMOTETomek 结合过采样和欠采样
    smote_tomek = SMOTETomek(
        smote=SMOTE(sampling_strategy=strategy, random_state=random_state),
        random_state=random_state
    )

    X_resampled, y_resampled = smote_tomek.fit_resample(X_train, y_train)

    after_counts = Counter(y_resampled)
    if class_mapping:
        after_counts_named = {class_mapping.get(k, k): v for k, v in after_counts.items()}
    else:
        after_counts_named = after_counts
    print(f'After augmentation: {after_counts_named}')
    print(f'Total samples after: {len(y_resampled)}')
    print(f'Samples increased from {len(y_train)} to {len(y_resampled)}')

    return X_resampled, y_resampled


def train_pointnet_classifier(train_features, train_labels, test_features, test_labels,
                              output_dir,
                              use_smote_tomek=True,
                              batch_size=32,
                              num_epochs=100,
                              learning_rate=0.001,
                              max_det_points=100,
                              device=None,
                              random_state=219,
                              class_mapping=None):
    """
    训练 PointNet 分类模型
    """
    # 设置设备
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n[Device] Using device: {device}')
    
    # train_features 和 test_features 是字典列表，每个dict包含 'trk_window' 和 'det_window'
    y_train = np.array(train_labels)
    y_test = np.array(test_labels)
    
    print(f'\n[Data Shape]')
    print(f'Training samples: {len(train_features)}')
    print(f'Test samples: {len(test_features)}')
    print(f'TRK window shape: {train_features[0]["trk_window"].shape}')
    print(f'DET window: list of {len(train_features[0]["det_window"])} frames')
    
    # 分析类别分布
    train_dist = analyze_class_distribution(y_train, 'Training set distribution', class_mapping)
    test_dist = analyze_class_distribution(y_test, 'Test set distribution', class_mapping)
    
    # 注意：对于point-based数据，SMOTE可能不太适用，因为数据是点云格式
    # 如果需要数据增强，可以考虑其他方法（如旋转、噪声等）
    if use_smote_tomek:
        print('\n[Warning] SMOTE+TomekLinks is not suitable for point-based data.')
        print('Skipping data augmentation. Consider implementing point cloud augmentation instead.')
        train_features_resampled, y_train_resampled = train_features, y_train
    else:
        train_features_resampled, y_train_resampled = train_features, y_train
    
    # 将标签重新映射到 0 开始的连续索引（PyTorch 要求）
    all_unique_labels = sorted(np.unique(np.concatenate([y_train_resampled, y_test])))
    label_to_idx = {label: idx for idx, label in enumerate(all_unique_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    
    # 保存标签映射
    with open(output_dir / 'label_mapping.pkl', 'wb') as f:
        pickle.dump({'label_to_idx': label_to_idx, 'idx_to_label': idx_to_label}, f)
    
    # 映射标签
    y_train_mapped = np.array([label_to_idx[label] for label in y_train_resampled])
    y_test_mapped = np.array([label_to_idx[label] for label in y_test])
    
    print(f'\n[Label Mapping]')
    print(f'Original labels: {all_unique_labels}')
    print(f'Mapped to indices: {[label_to_idx[l] for l in all_unique_labels]}')
    
    # 创建数据集和数据加载器
    train_dataset = PointBasedDataset(train_features_resampled, y_train_mapped, max_det_points=max_det_points)
    test_dataset = PointBasedDataset(test_features, y_test_mapped, max_det_points=max_det_points)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # 获取类别数量
    num_classes = len(all_unique_labels)
    
    print(f'\n[Model Configuration]')
    print(f'TRK feature dimension: 16')
    print(f'DET feature dimension: 15')
    print(f'Max DET points per frame: {max_det_points}')
    print(f'Number of classes: {num_classes}')
    print(f'Batch size: {batch_size}')
    print(f'Number of epochs: {num_epochs}')
    print(f'Learning rate: {learning_rate}')
    
    # 创建模型
    model = PointNetClassifier(
        trk_feature_dim=16,
        det_feature_dim=15,
        num_classes=num_classes,
        trk_embed_dim=64,
        det_embed_dim=64,
        max_det_points=max_det_points,
        dropout=0.3
    ).to(device)
    
    # 计算类别权重（处理不平衡）
    class_counts_mapped = Counter(y_train_mapped)
    total_samples = len(y_train_mapped)
    class_weights = torch.FloatTensor([
        total_samples / (num_classes * class_counts_mapped.get(i, 1)) 
        for i in range(num_classes)
    ]).to(device)
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True)
    
    # 训练循环
    print('\n' + '=' * 80)
    print('[Starting Training]')
    
    best_test_acc = 0.0
    best_model_state = None
    train_losses = []
    test_accuracies = []
    
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', bar_format=TQDM_BAR_FORMAT)
        for batch in pbar:
            trk_window = batch['trk_window'].to(device)
            det_window = batch['det_window'].to(device)
            det_mask = batch['det_mask'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = model(trk_window, det_window, det_mask)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * train_correct / train_total:.2f}%'
            })
        
        avg_train_loss = train_loss / len(train_loader)
        train_acc = 100 * train_correct / train_total
        
        # 验证阶段
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for batch in test_loader:
                trk_window = batch['trk_window'].to(device)
                det_window = batch['det_window'].to(device)
                det_mask = batch['det_mask'].to(device)
                labels = batch['label'].to(device)
                
                outputs = model(trk_window, det_window, det_mask)
                _, predicted = torch.max(outputs.data, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
        
        test_acc = 100 * test_correct / test_total
        train_losses.append(avg_train_loss)
        test_accuracies.append(test_acc)
        
        scheduler.step(avg_train_loss)
        
        print(f'Epoch {epoch+1}/{num_epochs} - Train Loss: {avg_train_loss:.4f}, '
              f'Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%')
        
        # 保存最佳模型
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_model_state = model.state_dict().copy()
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
                'max_det_points': max_det_points
            }, output_dir / 'best_model.pth')
    
    # 加载最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    print(f'\n[Training Complete] Best test accuracy: {best_test_acc:.2f}%')
    
    return model, train_features_resampled, test_features, y_train_resampled, y_test, label_to_idx, idx_to_label


def evaluate_model(model, train_features, test_features, y_train, y_test, output_dir, 
                  max_det_points=100, device=None, class_mapping=None, idx_to_label=None):
    """
    评估模型性能
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model.eval()
    
    # 创建数据加载器
    train_dataset = PointBasedDataset(train_features, y_train, max_det_points=max_det_points)
    test_dataset = PointBasedDataset(test_features, y_test, max_det_points=max_det_points)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # 预测
    y_pred_train_idx = []
    y_pred_test_idx = []
    
    with torch.no_grad():
        for batch in train_loader:
            trk_window = batch['trk_window'].to(device)
            det_window = batch['det_window'].to(device)
            det_mask = batch['det_mask'].to(device)
            
            outputs = model(trk_window, det_window, det_mask)
            _, predicted = torch.max(outputs, 1)
            y_pred_train_idx.extend(predicted.cpu().numpy())
        
        for batch in test_loader:
            trk_window = batch['trk_window'].to(device)
            det_window = batch['det_window'].to(device)
            det_mask = batch['det_mask'].to(device)
            
            outputs = model(trk_window, det_window, det_mask)
            _, predicted = torch.max(outputs, 1)
            y_pred_test_idx.extend(predicted.cpu().numpy())
    
    y_pred_train_idx = np.array(y_pred_train_idx)
    y_pred_test_idx = np.array(y_pred_test_idx)
    
    # 将预测结果映射回原始标签
    if idx_to_label is not None:
        y_pred_train = np.array([idx_to_label[idx] for idx in y_pred_train_idx])
        y_pred_test = np.array([idx_to_label[idx] for idx in y_pred_test_idx])
    else:
        y_pred_train = y_pred_train_idx
        y_pred_test = y_pred_test_idx
    
    # 计算指标
    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    
    train_balanced_accuracy = balanced_accuracy_score(y_train, y_pred_train)
    test_balanced_accuracy = balanced_accuracy_score(y_test, y_pred_test)
    
    print('\n' + '=' * 80)
    print('=== Model Performance ===')
    print(f'Training accuracy: {train_accuracy:.4f}')
    print(f'Test accuracy: {test_accuracy:.4f}')
    print(f'Training balanced accuracy: {train_balanced_accuracy:.4f}')
    print(f'Test balanced accuracy: {test_balanced_accuracy:.4f}')
    
    all_labels_numeric = sorted(np.unique(np.concatenate([y_test, y_pred_test.flatten()])))
    if class_mapping:
        all_labels_text = [class_mapping.get(label, f'Unknown_{label}') for label in all_labels_numeric]
    else:
        all_labels_text = [f'Class_{label}' for label in all_labels_numeric]
    
    print('\n=== Classification Report ===')
    print(classification_report(y_test, y_pred_test, labels=all_labels_numeric, 
                                target_names=all_labels_text, digits=4, zero_division=0))
    
    print('\n=== Confusion Matrix ===')
    cm = confusion_matrix(y_test, y_pred_test, labels=all_labels_numeric)
    print(cm)
    
    # 绘制混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=all_labels_text, yticklabels=all_labels_text)
    plt.title('Confusion Matrix - PointNet Classifier')
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 按类别性能分析
    print('\n=== Per-Class Performance ===')
    from sklearn.metrics import precision_recall_fscore_support
    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred_test, labels=all_labels_numeric, zero_division=0
    )
    
    performance_df = pd.DataFrame({
        'Class': all_labels_text,
        'Precision': precision,
        'Recall': recall,
        'F1_Score': f1,
        'Support': support
    })
    
    print(performance_df.round(4))
    performance_df.to_csv(output_dir / 'class_performance.csv', index=False, encoding='utf-8-sig')
    
    return performance_df


if __name__ == '__main__':
    # 获取脚本所在目录的父目录（项目根目录）
    script_dir = osp.dirname(osp.abspath(__file__))
    project_root = osp.dirname(script_dir) if osp.basename(script_dir) == 'utils' else script_dir

    parser = argparse.ArgumentParser(description='Train PointPillars classification model')

    parser.add_argument('--data-dir', type=str, default=osp.join(project_root, 'data', 'classification_data'), 
                        help='Data root directory')
    parser.add_argument('--data-path-pattern', type=str, 
                        default=osp.join(project_root, 'data', 'pair_data_mobile', '*_export-pair_data_mobile_dict_mobile.pkl'), 
                        help='Data path pattern (default: mobile radar data)')
    parser.add_argument('--output-dir', type=str, default=osp.join(project_root, 'results_mobile', 'checkpoints'), 
                        help='Output directory')

    parser.add_argument('--use-gpu', action='store_true', default=True, help='Use GPU')
    parser.add_argument('--use-stratified-split', action='store_false', default=False, help='Use stratified split')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test size (only used with stratified split)')
    parser.add_argument('--test-file-idx', type=int, nargs='+', default=[1], 
                        help='Test file indices: [1] means file index 1 is test set, others are training set')

    parser.add_argument('--window-size', type=int, default=8, help='Window size')
    parser.add_argument('--remap', type=str, default='multi-class', choices=['binary', 'multi-class'], help='Remap')
    parser.add_argument('--task', type=str, default='whole', choices=['rca', 'cca', 'whole'], help='Task')
    parser.add_argument('--down-edge-distance', type=int, default=60, help='Down edge distance')
    parser.add_argument('--up-edge-distance', type=int, default=150, help='Up edge distance')

    parser.add_argument('--use-smote-tomek', action='store_true', default=True, help='Use SMOTE + TomekLinks')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size')
    parser.add_argument('--num-epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--random-state', type=int, default=219, help='Random state')

    args = parser.parse_args()

    output_dir = Path(args.output_dir) / datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    log_file_path = output_dir / 'run.log'
    original_stdout = sys.stdout

    CLASS_MAPPING = {
        1: 'Small Car',
        2: 'Medium Car',
        3: 'Large Car',
        4: 'Motorcycle',
        5: 'Bicycle',
        6: 'Wide Large Target',
        7: 'Pedestrian',
        8: 'Unknown Target',
        9: 'Electric Vehicle',
    } if args.remap == 'multi-class' else {
        0: 'Non-Motor Vehicle',
        1: 'Motor Vehicle',
    }

    try:
        sys.stdout = Logger(str(log_file_path), original_stdout)
        
        print('\n' + '=' * 80)
        print(f'[Output directory]')
        print(Fore.MAGENTA + f'  ./{output_dir}'.replace('\\', '/') + Style.RESET_ALL)

        print('\n' + '=' * 80)
        print('[Class mapping]')
        class_mapping_str = ''
        for class_id, class_name in CLASS_MAPPING.items():
            class_mapping_str += f'  {class_id}: {class_name};'
        print(Fore.MAGENTA + class_mapping_str[:-1] + Style.RESET_ALL)

        print('\n' + '=' * 80)
        if args.use_gpu and torch.cuda.is_available():
            print('[GPU Acceleration] ' + Fore.GREEN + 'GPU acceleration: ENABLED' + Style.RESET_ALL)
            print(f'  - GPU device: {torch.cuda.get_device_name(0)}')
        else:
            print('[GPU Acceleration] ' + Fore.RED + 'GPU acceleration: DISABLED (CPU mode)' + Style.RESET_ALL)

        print('\n' + '=' * 80)
        print('[Data Source] ' + Fore.GREEN + 'Using Mobile Radar Data (pair_data_mobile)' + Style.RESET_ALL)
        print(f'  - Test file indices: {args.test_file_idx}')
        print(f'  - Training set: all files except indices {args.test_file_idx}')
        print(f'  - Test set: files at indices {args.test_file_idx}')

        print('\n' + '=' * 80)
        print('[Model Configuration]')
        print(f'  - Model: PointNet Classifier (Point-Based Radar Processing)')
        print(f'  - SMOTE + TomekLinks: {"ENABLED" if args.use_smote_tomek else "DISABLED"} (Note: May not be suitable for point-based data)')
        print(f'  - Batch size: {args.batch_size}')
        print(f'  - Number of epochs: {args.num_epochs}')
        print(f'  - Learning rate: {args.learning_rate}')
        print(f'  - Max DET points per frame: 100')

        print('\n' + '=' * 80)
        train_features, train_labels, test_features, test_labels = load_classification_data(
            data_dir=args.data_dir,
            data_path_pattern=args.data_path_pattern,
            window_size=args.window_size,
            remap=args.remap,
            task=args.task,
            down_edge_distance=args.down_edge_distance,
            up_edge_distance=args.up_edge_distance,
            stratified_split=args.use_stratified_split,
            test_size=args.test_size,
            test_file_idx=args.test_file_idx,
            verbose=True,
        )

        device = torch.device('cuda' if (args.use_gpu and torch.cuda.is_available()) else 'cpu')
        
        model, train_features_resampled, test_features, y_train_resampled, y_test, label_to_idx, idx_to_label = train_pointnet_classifier(
            train_features=train_features,
            train_labels=train_labels,
            test_features=test_features,
            test_labels=test_labels,
            output_dir=output_dir,
            use_smote_tomek=args.use_smote_tomek,
            batch_size=args.batch_size,
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            max_det_points=100,
            device=device,
            random_state=args.random_state,
            class_mapping=CLASS_MAPPING,
        )

        evaluate_model(
            model=model,
            train_features=train_features_resampled,
            test_features=test_features,
            y_train=y_train_resampled,
            y_test=y_test,
            output_dir=output_dir,
            max_det_points=100,
            device=device,
            class_mapping=CLASS_MAPPING,
            idx_to_label=idx_to_label,
        )
        
        print('\n' + '=' * 80)
        print(Fore.GREEN + '[Training Complete]' + Style.RESET_ALL)
        print(f'Results saved to: {output_dir}')
        
    finally:
        sys.stdout.log.close()
        sys.stdout = original_stdout