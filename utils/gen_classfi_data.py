import os
import os.path as osp
import pickle
import glob
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm


def extract_features_from_window(window_data, window_size=8):
    features = {}
    
    frame_numbers = sorted(window_data.keys())
    
    if len(frame_numbers) != window_size:
        return None
        
    trk_positions_x = []
    trk_positions_y = []
    trk_velocities_x = []
    trk_velocities_y = []
    trk_accelerations_x = []
    trk_accelerations_y = []
    trk_sizes_x = []
    trk_sizes_y = []
    
    det_ranges = []
    det_speeds = []
    det_azimuths = []
    det_snr = []
    det_peak_vals = []
    det_vehicle_lengths = []
    det_count_per_frame = []
    
    for frame_num in frame_numbers:
        frame_data = window_data[frame_num]
        
        trk = frame_data['trk']
        det = frame_data['det']
        
        trk_positions_x.append(trk['x'])
        trk_positions_y.append(trk['y'])
        trk_velocities_x.append(trk['xd'])
        trk_velocities_y.append(trk['yd'])
        trk_accelerations_x.append(trk['xa'])
        trk_accelerations_y.append(trk['ya'])
        trk_sizes_x.append(trk['xSize'])
        trk_sizes_y.append(trk['ySize'])
        
        if not det.empty:
            frame_det_ranges = det['range'].tolist()
            frame_det_speeds = det['speed'].tolist()
            frame_det_azimuths = det['sinAzim'].tolist()
            frame_det_snr = det['dopplerSNRdB'].tolist()
            frame_det_peak_vals = det['peakVal'].tolist()
            frame_det_vehicle_lengths = det['vehicleLength'].tolist()
            
            det_ranges.extend(frame_det_ranges)
            det_speeds.extend(frame_det_speeds)
            det_azimuths.extend(frame_det_azimuths)
            det_snr.extend(frame_det_snr)
            det_peak_vals.extend(frame_det_peak_vals)
            det_vehicle_lengths.extend(frame_det_vehicle_lengths)
            det_count_per_frame.append(len(frame_det_ranges))
        else:
            det_count_per_frame.append(0)
    
    features['window_size'] = window_size
    features['frame_span'] = max(frame_numbers) - min(frame_numbers) + 1
    
    trk_positions_x = np.array(trk_positions_x)
    trk_positions_y = np.array(trk_positions_y)
    trk_velocities_x = np.array(trk_velocities_x)
    trk_velocities_y = np.array(trk_velocities_y)
    trk_accelerations_x = np.array(trk_accelerations_x)
    trk_accelerations_y = np.array(trk_accelerations_y)
    trk_sizes_x = np.array(trk_sizes_x)
    trk_sizes_y = np.array(trk_sizes_y)
    
    features['trk_x_mean'] = np.mean(trk_positions_x)
    features['trk_x_std'] = np.std(trk_positions_x)
    features['trk_x_min'] = np.min(trk_positions_x)
    features['trk_x_max'] = np.max(trk_positions_x)
    features['trk_x_range'] = np.max(trk_positions_x) - np.min(trk_positions_x)
    features['trk_x_start'] = trk_positions_x[0]
    features['trk_x_end'] = trk_positions_x[-1]
    features['trk_x_delta'] = trk_positions_x[-1] - trk_positions_x[0]
    
    features['trk_y_mean'] = np.mean(trk_positions_y)
    features['trk_y_std'] = np.std(trk_positions_y)
    features['trk_y_min'] = np.min(trk_positions_y)
    features['trk_y_max'] = np.max(trk_positions_y)
    features['trk_y_range'] = np.max(trk_positions_y) - np.min(trk_positions_y)
    features['trk_y_start'] = trk_positions_y[0]
    features['trk_y_end'] = trk_positions_y[-1]
    features['trk_y_delta'] = trk_positions_y[-1] - trk_positions_y[0]
    
    features['trk_vx_mean'] = np.mean(trk_velocities_x)
    features['trk_vx_std'] = np.std(trk_velocities_x)
    features['trk_vx_min'] = np.min(trk_velocities_x)
    features['trk_vx_max'] = np.max(trk_velocities_x)
    features['trk_vx_start'] = trk_velocities_x[0]
    features['trk_vx_end'] = trk_velocities_x[-1]
    
    features['trk_vy_mean'] = np.mean(trk_velocities_y)
    features['trk_vy_std'] = np.std(trk_velocities_y)
    features['trk_vy_min'] = np.min(trk_velocities_y)
    features['trk_vy_max'] = np.max(trk_velocities_y)
    features['trk_vy_start'] = trk_velocities_y[0]
    features['trk_vy_end'] = trk_velocities_y[-1]
    
    trk_speeds = np.sqrt(trk_velocities_x**2 + trk_velocities_y**2)
    features['trk_speed_mean'] = np.mean(trk_speeds)
    features['trk_speed_std'] = np.std(trk_speeds)
    features['trk_speed_max'] = np.max(trk_speeds)
    features['trk_speed_min'] = np.min(trk_speeds)
    features['trk_speed_start'] = trk_speeds[0]
    features['trk_speed_end'] = trk_speeds[-1]
    
    features['trk_ax_mean'] = np.mean(trk_accelerations_x)
    features['trk_ax_std'] = np.std(trk_accelerations_x)
    features['trk_ay_mean'] = np.mean(trk_accelerations_y)
    features['trk_ay_std'] = np.std(trk_accelerations_y)
    
    features['trk_size_x_mean'] = np.mean(trk_sizes_x)
    features['trk_size_x_std'] = np.std(trk_sizes_x)
    features['trk_size_y_mean'] = np.mean(trk_sizes_y)
    features['trk_size_y_std'] = np.std(trk_sizes_y)
    features['trk_size_area_mean'] = np.mean(trk_sizes_x * trk_sizes_y)
    features['trk_size_area_std'] = np.std(trk_sizes_x * trk_sizes_y)
    
    trajectory_distances = np.sqrt(np.diff(trk_positions_x)**2 + np.diff(trk_positions_y)**2)
    features['trajectory_length'] = np.sum(trajectory_distances)
    features['trajectory_mean_step'] = np.mean(trajectory_distances)
    features['trajectory_std_step'] = np.std(trajectory_distances)
    
    features['total_displacement'] = np.sqrt((trk_positions_x[-1] - trk_positions_x[0])**2 + 
                                           (trk_positions_y[-1] - trk_positions_y[0])**2)
    
    if det_ranges:
        det_ranges = np.array(det_ranges)
        det_speeds = np.array(det_speeds)
        det_azimuths = np.array(det_azimuths)
        det_snr = np.array(det_snr)
        det_peak_vals = np.array(det_peak_vals)
        det_vehicle_lengths = np.array(det_vehicle_lengths)
        
        features['det_range_mean'] = np.mean(det_ranges)
        features['det_range_std'] = np.std(det_ranges)
        features['det_range_min'] = np.min(det_ranges)
        features['det_range_max'] = np.max(det_ranges)
        
        features['det_speed_mean'] = np.mean(det_speeds)
        features['det_speed_std'] = np.std(det_speeds)
        features['det_speed_min'] = np.min(det_speeds)
        features['det_speed_max'] = np.max(det_speeds)
        
        features['det_azim_mean'] = np.mean(det_azimuths)
        features['det_azim_std'] = np.std(det_azimuths)
        
        features['det_snr_mean'] = np.mean(det_snr)
        features['det_snr_std'] = np.std(det_snr)
        features['det_snr_max'] = np.max(det_snr)
        features['det_snr_min'] = np.min(det_snr)
        
        features['det_peak_mean'] = np.mean(det_peak_vals)
        features['det_peak_std'] = np.std(det_peak_vals)
        features['det_peak_max'] = np.max(det_peak_vals)
        features['det_peak_min'] = np.min(det_peak_vals)
        
        features['det_length_mean'] = np.mean(det_vehicle_lengths)
        features['det_length_std'] = np.std(det_vehicle_lengths)
        features['det_length_max'] = np.max(det_vehicle_lengths)
        features['det_length_min'] = np.min(det_vehicle_lengths)
        
        features['det_count_total'] = len(det_ranges)
        features['det_count_per_frame_mean'] = np.mean(det_count_per_frame)
        features['det_count_per_frame_std'] = np.std(det_count_per_frame)
        features['det_count_per_frame_max'] = np.max(det_count_per_frame)
    else:
        det_feature_keys = ['det_range_mean', 'det_range_std', 'det_range_min', 'det_range_max',
                           'det_speed_mean', 'det_speed_std', 'det_speed_min', 'det_speed_max',
                           'det_azim_mean', 'det_azim_std',
                           'det_snr_mean', 'det_snr_std', 'det_snr_max', 'det_snr_min',
                           'det_peak_mean', 'det_peak_std', 'det_peak_max', 'det_peak_min',
                           'det_length_mean', 'det_length_std', 'det_length_max', 'det_length_min',
                           'det_count_total', 'det_count_per_frame_mean', 'det_count_per_frame_std', 'det_count_per_frame_max']
        for key in det_feature_keys:
            features[key] = 0
    
    return features


def load_track_data(data_path_pattern):
    pair_data_dict_list = sorted(glob.glob(data_path_pattern))
    train_obj_list = []
    test_obj_list = []

    for idx, pair_data_dict_path in enumerate(pair_data_dict_list):
        pair_data_dict = pickle.load(open(pair_data_dict_path, 'rb'))
        current_obj_list = []

        for trk_id, trk_data in tqdm(pair_data_dict.items(), desc=f'Loading {osp.basename(pair_data_dict_path)}'):
            trk_category = trk_data['category']
            trk_data = trk_data['trk']

            current_obj_list.append({
                'trk_category': trk_category,
                'trk_data': trk_data
            })

        if idx != 1:
            train_obj_list.extend(current_obj_list)
            print(f'Added {len(current_obj_list)} objects to training set from file {idx+1}')
        else:
            test_obj_list.extend(current_obj_list)
            print(f'Added {len(current_obj_list)} objects to test set from file {idx+1}')

    print(f'Total training objects: {len(train_obj_list)}')
    print(f'Total test objects: {len(test_obj_list)}')

    return train_obj_list, test_obj_list


def generate_windowed_features(trk_obj_list, window_size=8):
    feature_list = []
    label_list = []
    window_count = 0
    
    print('Starting sliding window feature extraction...')
    for obj_idx, obj in enumerate(tqdm(trk_obj_list, desc='Processing objects')):
        trk_data = obj['trk_data']
        category = obj['trk_category']
        
        frame_numbers = sorted(trk_data.keys())
        
        if len(frame_numbers) < window_size:
            continue
            
        for i in range(len(frame_numbers) - window_size + 1):
            window_frames = frame_numbers[i:i+window_size]
            window_data = {frame: trk_data[frame] for frame in window_frames}
            
            features = extract_features_from_window(window_data, window_size)
            if features is not None:
                feature_list.append(features)
                label_list.append(category)
                window_count += 1
    
    print(f'Successfully extracted {len(feature_list)} window samples with features')
    print(f'Average samples per target: {window_count/len(trk_obj_list):.1f} samples')
    
    return feature_list, label_list


def analyze_class_distribution(labels, title="Class Distribution"):
    """分析并可视化类别分布"""
    label_counts = Counter(labels)
    print(f'\n{title}:')
    
    total_samples = len(labels)
    for label, count in sorted(label_counts.items()):
        percentage = (count / total_samples) * 100
        print(f'  类别 {label}: {count} 样本 ({percentage:.2f}%)')
    
    # 计算不均衡比率
    max_count = max(label_counts.values())
    min_count = min(label_counts.values())
    imbalance_ratio = max_count / min_count
    print(f'不均衡比率: {imbalance_ratio:.2f}:1 (最多类/最少类)')
    
    return label_counts

def calculate_class_weights(y_train):
    """计算类别权重"""
    unique_classes = np.unique(y_train)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=unique_classes,
        y=y_train
    )
    class_weight_dict = dict(zip(unique_classes, class_weights))
    
    print('\n计算得到的类别权重:')
    for class_label, weight in sorted(class_weight_dict.items()):
        print(f'  类别 {class_label}: {weight:.4f}')
    
    return class_weight_dict

def apply_smote_sampling(X_train, y_train, strategy='auto', random_state=219):
    """使用SMOTE进行数据增强"""
    print('\n应用SMOTE数据增强...')
    print(f'SMOTE前样本分布: {Counter(y_train)}')
    
    # 使用SMOTETomek组合方法，既过采样又清理边界样本
    smote_tomek = SMOTETomek(
        smote=SMOTE(sampling_strategy=strategy, random_state=random_state),
        random_state=random_state
    )
    
    X_resampled, y_resampled = smote_tomek.fit_resample(X_train, y_train)
    
    print(f'SMOTE后样本分布: {Counter(y_resampled)}')
    print(f'总样本数从 {len(y_train)} 增加到 {len(y_resampled)}')
    
    return X_resampled, y_resampled

def train_classifier(train_features, train_labels, test_features, test_labels, 
                    use_class_weights=True, use_smote=True, random_state=219):
    X_train = pd.DataFrame(train_features)
    y_train = np.array(train_labels)
    X_test = pd.DataFrame(test_features)
    y_test = np.array(test_labels)
    
    print(f'Training feature matrix shape: {X_train.shape}')
    print(f'Test feature matrix shape: {X_test.shape}')
    
    # 分析原始类别分布
    train_dist = analyze_class_distribution(y_train, "训练集原始类别分布")
    test_dist = analyze_class_distribution(y_test, "测试集类别分布")
    
    # 应用SMOTE数据增强
    if use_smote:
        X_train_resampled, y_train_resampled = apply_smote_sampling(X_train, y_train, random_state=random_state)
        analyze_class_distribution(y_train_resampled, "SMOTE后训练集类别分布")
    else:
        X_train_resampled, y_train_resampled = X_train, y_train
    
    # 设置CatBoost参数
    catboost_params = {
        'iterations': 1500,  # 增加迭代次数
        'depth': 8,          # 增加树深度
        'learning_rate': 0.05,  # 降低学习率
        'loss_function': 'MultiClass',
        'random_seed': random_state,
        'verbose': 100,
        'early_stopping_rounds': 100,  # 早停
        'thread_count': -1,    # 使用所有CPU核心
    }
    
    # 处理类别不均衡的参数
    if use_class_weights:
        # 使用CatBoost内置的自动类别权重平衡
        catboost_params['auto_class_weights'] = 'Balanced'
        print('\n使用CatBoost自动类别权重平衡')
    
    print('\nCatBoost分类器参数:')
    for key, value in catboost_params.items():
        print(f'  {key}: {value}')
    
    print('\n开始CatBoost分类器训练...')
    model = CatBoostClassifier(**catboost_params)
    
    # 训练模型
    model.fit(
        X_train_resampled, 
        y_train_resampled, 
        eval_set=(X_test, y_test), 
        use_best_model=True
    )
    
    return model, X_train_resampled, X_test, y_train_resampled, y_test


def evaluate_model(model, X_train, X_test, y_train, y_test):
    """增强的模型评估函数，特别针对不均衡数据"""
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # 基本准确率指标
    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    
    # 平衡准确率（对不均衡数据更有意义）
    train_balanced_accuracy = balanced_accuracy_score(y_train, y_pred_train)
    test_balanced_accuracy = balanced_accuracy_score(y_test, y_pred_test)
    
    print('\n=== 模型性能评估 ===')
    print(f'训练集准确率: {train_accuracy:.4f}')
    print(f'测试集准确率: {test_accuracy:.4f}')
    print(f'训练集平衡准确率: {train_balanced_accuracy:.4f}')
    print(f'测试集平衡准确率: {test_balanced_accuracy:.4f}')
    
    print('\n=== 详细分类报告 ===')
    print(classification_report(y_test, y_pred_test, digits=4))
    
    print('\n=== 混淆矩阵 ===')
    cm = confusion_matrix(y_test, y_pred_test)
    print(cm)
    
    # 可视化混淆矩阵
    plt.figure(figsize=(10, 8))
    unique_labels = sorted(np.unique(y_test))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=unique_labels, yticklabels=unique_labels)
    plt.title('混淆矩阵')
    plt.xlabel('预测类别')
    plt.ylabel('真实类别')
    plt.tight_layout()
    plt.savefig('./results/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 按类别分析性能
    print('\n=== 各类别详细性能 ===')
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, support = precision_recall_fscore_support(y_test, y_pred_test)
    
    performance_df = pd.DataFrame({
        '类别': unique_labels,
        '精确率': precision,
        '召回率': recall,
        'F1分数': f1,
        '测试样本数': support
    })
    
    print(performance_df.round(4))
    
    # 保存性能报告
    performance_df.to_csv('./results/class_performance.csv', index=False, encoding='utf-8-sig')
    
    # 特征重要性分析
    feature_importance = model.get_feature_importance()
    feature_names = X_train.columns
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    print('\n=== 特征重要性 (前15个) ===')
    print(importance_df.head(15))
    
    # 保存特征重要性
    importance_df.to_csv('./results/feature_importance.csv', index=False, encoding='utf-8-sig')
    
    # 绘制特征重要性图
    plt.figure(figsize=(12, 8))
    top_features = importance_df.head(20)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('特征重要性')
    plt.title('前20个最重要特征')
    plt.tight_layout()
    plt.savefig('./results/feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return importance_df, performance_df


def main(data_path_pattern='./data/pair_data/172.21.213.76_MSF_TRK_20251020_*_export-pair_data_dict.pkl', 
         window_size=8, random_state=219):
    
    train_obj_list, test_obj_list = load_track_data(data_path_pattern)
    
    print('Generating features for training set...')
    train_features, train_labels = generate_windowed_features(train_obj_list, window_size)
    
    print('Generating features for test set...')
    test_features, test_labels = generate_windowed_features(test_obj_list, window_size)
    
    model, X_train, X_test, y_train, y_test = train_classifier(train_features, train_labels, test_features, test_labels, random_state)
    
    importance_df = evaluate_model(model, X_train, X_test, y_train, y_test)
    
    return model, importance_df


if __name__ == '__main__':
    main()
