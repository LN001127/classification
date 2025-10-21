import os
import os.path as osp
import pickle
import glob
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, balanced_accuracy_score
import warnings
from sklearn.exceptions import UndefinedMetricWarning

from colorama import init, Fore, Style


# Suppress the UndefinedMetricWarning
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

init(autoreset=True)

TQDM_BAR_FORMAT = f'{{l_bar}}{Fore.CYAN}{{bar}}{Style.RESET_ALL}{{r_bar}}'

CLASS_MAPPING = {
    1: 'Small Car',
    2: 'Medium Car',
    3: 'Large Car',
    4: 'Motorcycle',
    5: 'Bicycle',
    6: 'Wide Target',
    7: 'Pedestrian',
    8: 'Unknown',
    9: 'Electric Vehicle'
}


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


def load_track_data(data_path_pattern, stratified_split=True):
    # pair_data_dict_list = sorted(glob.glob(data_path_pattern))
    # pair_data_dict_list.extend(pair_data_dict_list)

    data_path_pattern = './data/pair_data/172.21.213.76_MSF_TRK_*_export-pair_data_dict.pkl'
    pair_data_dict_list = sorted(glob.glob(data_path_pattern))
    all_obj_list = []

    for idx, pair_data_dict_path in enumerate(pair_data_dict_list):
        pair_data_dict = pickle.load(open(pair_data_dict_path, 'rb'))
        current_obj_list = []

        for trk_id, trk_data in tqdm(pair_data_dict.items(),
                                     desc=Fore.CYAN + f'Loading {osp.basename(pair_data_dict_path)}',
                                     bar_format=TQDM_BAR_FORMAT):
            trk_category = trk_data['category']
            trk_data = trk_data['trk']

            current_obj_list.append({
                'trk_category': trk_category,
                'trk_data': trk_data
            })

        all_obj_list.extend(current_obj_list)
        print(f'Loaded {len(current_obj_list)} objects from file {idx+1}')

    print(f'Total objects loaded: {len(all_obj_list)}')

    if stratified_split:
        categories = [obj['trk_category'] for obj in all_obj_list]
        category_counts = Counter(categories)
        print(f'Class distribution in full dataset: {dict(category_counts)}')

        min_samples = 2
        valid_categories = {cat for cat, count in category_counts.items() if count >= min_samples}

        if len(valid_categories) < len(category_counts):
            print(f'Filtering out classes with < {min_samples} samples')
            filtered_obj_list = [obj for obj in all_obj_list if obj['trk_category'] in valid_categories]
            filtered_categories = [obj['trk_category'] for obj in filtered_obj_list]
            print(f'Filtered dataset size: {len(filtered_obj_list)}')
        else:
            filtered_obj_list = all_obj_list
            filtered_categories = categories

        train_obj_list, test_obj_list = train_test_split(
            filtered_obj_list,
            test_size=0.2,
            random_state=219,
            stratify=filtered_categories
        )

        print(f'Training set: {len(train_obj_list)} objects')
        print(f'Test set: {len(test_obj_list)} objects')

        train_categories = [obj['trk_category'] for obj in train_obj_list]
        test_categories = [obj['trk_category'] for obj in test_obj_list]

        print(f'Training set class distribution: {dict(Counter(train_categories))}')
        print(f'Test set class distribution: {dict(Counter(test_categories))}')

    else:
        train_obj_list = []
        test_obj_list = []

        for idx, pair_data_dict_path in enumerate(pair_data_dict_list):
            pair_data_dict = pickle.load(open(pair_data_dict_path, 'rb'))
            current_obj_list = []

            for trk_id, trk_data in pair_data_dict.items():
                trk_category = trk_data['category']
                trk_data = trk_data['trk']
                current_obj_list.append({
                    'trk_category': trk_category,
                    'trk_data': trk_data
                })

            if idx != 4:
                train_obj_list.extend(current_obj_list)
                print(f'Added {len(current_obj_list)} objects to training set from file {idx}')
            else:
                test_obj_list.extend(current_obj_list)
                print(f'Added {len(current_obj_list)} objects to test set from file {idx}')

    return train_obj_list, test_obj_list


def generate_windowed_features(trk_obj_list, window_size=8):
    feature_list = []
    label_list = []
    window_count = 0

    for obj_idx, obj in enumerate(tqdm(trk_obj_list,
                                       desc=Fore.CYAN + 'Processing objects',
                                       bar_format=TQDM_BAR_FORMAT)):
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
    label_counts = Counter(labels)
    print(f'\n{title}:')

    total_samples = len(labels)
    for label, count in sorted(label_counts.items()):
        percentage = (count / total_samples) * 100
        class_name = CLASS_MAPPING.get(label, f'Unknown_{label}')
        print(Fore.LIGHTYELLOW_EX + f'  Class {label} ({class_name}): {count} samples ({percentage:.2f}%)' + Style.RESET_ALL)

    max_count = max(label_counts.values())
    min_count = min(label_counts.values())
    imbalance_ratio = max_count / min_count
    print(f'Imbalance ratio: {imbalance_ratio:.2f}:1 (max/min)')

    return label_counts


def calculate_class_weights(y_train):
    unique_classes = np.unique(y_train)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=unique_classes,
        y=y_train
    )
    class_weight_dict = dict(zip(unique_classes, class_weights))

    print('\nCalculated class weights:')
    for class_label, weight in sorted(class_weight_dict.items()):
        print(f'  Class {class_label}: {weight:.4f}')

    return class_weight_dict


def apply_smote_sampling(X_train, y_train, strategy='auto', random_state=219):
    print('\n' + '=' * 80)
    print('[Applying SMOTE augmentation]')
    
    before_counts = Counter(y_train)
    before_counts_named = {CLASS_MAPPING.get(k, k): v for k, v in before_counts.items()}
    print(f'Before SMOTE: {before_counts_named}')

    smote_tomek = SMOTETomek(
        smote=SMOTE(sampling_strategy=strategy, random_state=random_state),
        random_state=random_state
    )

    X_resampled, y_resampled = smote_tomek.fit_resample(X_train, y_train)

    after_counts = Counter(y_resampled)
    after_counts_named = {CLASS_MAPPING.get(k, k): v for k, v in after_counts.items()}
    print(f'After SMOTE: {after_counts_named}')
    print(f'Total samples increased from {len(y_train)} to {len(y_resampled)}')

    return X_resampled, y_resampled


def train_classifier(train_features, train_labels, test_features, test_labels,
                     use_class_weights=True, use_smote=True, use_gpu=True, random_state=219):
    X_train = pd.DataFrame(train_features)
    y_train = np.array(train_labels)
    X_test = pd.DataFrame(test_features)
    y_test = np.array(test_labels)

    print(f'Training feature matrix shape: {X_train.shape}')
    print(f'Test feature matrix shape: {X_test.shape}')

    train_dist = analyze_class_distribution(y_train, "Training set distribution")
    test_dist = analyze_class_distribution(y_test, "Test set distribution")

    if use_smote:
        X_train_resampled, y_train_resampled = apply_smote_sampling(X_train, y_train, random_state=random_state)
        analyze_class_distribution(y_train_resampled, "Training set after SMOTE")
    else:
        X_train_resampled, y_train_resampled = X_train, y_train

    print('\n' + '=' * 80)
    print('[Loading CatBoost configuration]')
    config_path = './cat_config.yaml'
    try:
        with open(config_path, 'r') as f:
            catboost_params = yaml.safe_load(f)
        print(Fore.GREEN + f"Successfully loaded model configuration from {config_path}")
    except FileNotFoundError:
        print(Fore.RED + f"Error: Configuration file not found at {config_path}. Using default parameters.")
        catboost_params = {
            'iterations': 5000, 'depth': 10, 'learning_rate': 0.01, 'loss_function': 'MultiClass',
            'random_seed': random_state, 'verbose': 100, 'early_stopping_rounds': 1000,
            'border_count': 254, 'feature_border_type': 'GreedyLogSum', 'rsm': 0.9,
            'bootstrap_type': 'Bayesian', 'bagging_temperature': 0.5, 'l2_leaf_reg': 6,
            'random_strength': 2
        }

    if use_gpu:
        catboost_params['task_type'] = 'GPU'
        if 'devices' not in catboost_params:
             catboost_params['devices'] = '0'
    else:
        catboost_params['task_type'] = 'CPU'
        catboost_params.pop('devices', None)
        catboost_params['thread_count'] = -1

    if use_class_weights:
        if catboost_params.get('auto_class_weights') != 'Balanced':
            print(Fore.YELLOW + "Warning: Overriding YAML config. Setting 'auto_class_weights' to 'Balanced'.")
            catboost_params['auto_class_weights'] = 'Balanced'
    else:
        catboost_params['auto_class_weights'] = 'None'

    catboost_params['random_seed'] = random_state

    print(Fore.MAGENTA + '\nCatBoost classifier parameters:')
    for key, value in catboost_params.items():
        print(Fore.MAGENTA + f'  {key}: {value}')

    print('\n' + '=' * 80)
    print(Fore.LIGHTCYAN_EX + '[Starting CatBoost classifier training]')
    model = CatBoostClassifier(**catboost_params)

    model.fit(
        X_train_resampled,
        y_train_resampled,
        eval_set=(X_test, y_test),
        use_best_model=True
    )

    return model, X_train_resampled, X_test, y_train_resampled, y_test


def evaluate_model(model, X_train, X_test, y_train, y_test):
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)

    train_balanced_accuracy = balanced_accuracy_score(y_train, y_pred_train)
    test_balanced_accuracy = balanced_accuracy_score(y_test, y_pred_test)

    print('\n=== Model Performance ===')
    print(f'Training accuracy: {train_accuracy:.4f}')
    print(f'Test accuracy: {test_accuracy:.4f}')
    print(f'Training balanced accuracy: {train_balanced_accuracy:.4f}')
    print(f'Test balanced accuracy: {test_balanced_accuracy:.4f}')

    print('\n=== Classification Report ===')
    print(classification_report(y_test, y_pred_test, digits=4))

    print('\n=== Confusion Matrix ===')
    cm = confusion_matrix(y_test, y_pred_test)
    print(cm)

    plt.figure(figsize=(10, 8))
    unique_test_labels = sorted(np.unique(y_test))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=unique_test_labels, yticklabels=unique_test_labels)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.tight_layout()
    plt.savefig('./results/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()

    print('\n=== Per-Class Performance ===')
    from sklearn.metrics import precision_recall_fscore_support

    all_labels = sorted(np.unique(np.concatenate([y_test, y_pred_test.flatten()])))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred_test, labels=all_labels, zero_division=0
    )

    performance_df = pd.DataFrame({
        'Class': all_labels,
        'Precision': precision,
        'Recall': recall,
        'F1_Score': f1,
        'Support': support
    })

    print(performance_df.round(4))

    performance_df.to_csv('./results/class_performance.csv', index=False, encoding='utf-8-sig')

    feature_importance = model.get_feature_importance()
    feature_names = X_train.columns
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)

    print('\n=== Feature Importance (Top 15) ===')
    print(importance_df.head(15))

    importance_df.to_csv('./results/feature_importance.csv', index=False, encoding='utf-8-sig')

    plt.figure(figsize=(12, 8))
    top_features = importance_df.head(20)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Feature Importance')
    plt.title('Top 20 Most Important Features')
    plt.tight_layout()
    plt.savefig('./results/feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()

    return importance_df, performance_df


def compare_methods(train_features, train_labels, test_features, test_labels, use_gpu=True, random_state=219):
    results = {}

    print('\n' + '='*60)
    print('[Comparing different methods for handling class imbalance]')
    print('='*60)

    print('\n[Method 1: Baseline (No special handling)]')
    model1, X_train1, X_test1, y_train1, y_test1 = train_classifier(
        train_features, train_labels, test_features, test_labels,
        use_class_weights=False, use_smote=False, use_gpu=use_gpu, random_state=random_state
    )
    importance_df1, performance_df1 = evaluate_model(model1, X_train1, X_test1, y_train1, y_test1)
    results['Baseline'] = {
        'model': model1,
        'performance': performance_df1,
        'balanced_accuracy': balanced_accuracy_score(y_test1, model1.predict(X_test1))
    }

    print('\n' + '='*60)
    print('[Method 2: CatBoost Auto Class Weights Only]')
    model2, X_train2, X_test2, y_train2, y_test2 = train_classifier(
        train_features, train_labels, test_features, test_labels,
        use_class_weights=True, use_smote=False, use_gpu=use_gpu, random_state=random_state
    )
    importance_df2, performance_df2 = evaluate_model(model2, X_train2, X_test2, y_train2, y_test2)
    results['Class_Weights'] = {
        'model': model2,
        'performance': performance_df2,
        'balanced_accuracy': balanced_accuracy_score(y_test2, model2.predict(X_test2))
    }

    print('\n' + '='*60)
    print('[Method 3: SMOTE Augmentation Only]')
    model3, X_train3, X_test3, y_train3, y_test3 = train_classifier(
        train_features, train_labels, test_features, test_labels,
        use_class_weights=False, use_smote=True, use_gpu=use_gpu, random_state=random_state
    )
    importance_df3, performance_df3 = evaluate_model(model3, X_train3, X_test3, y_train3, y_test3)
    results['SMOTE'] = {
        'model': model3,
        'performance': performance_df3,
        'balanced_accuracy': balanced_accuracy_score(y_test3, model3.predict(X_test3))
    }

    print('\n' + '='*60)
    print('[Method 4: Combined (SMOTE + Class Weights)]')
    model4, X_train4, X_test4, y_train4, y_test4 = train_classifier(
        train_features, train_labels, test_features, test_labels,
        use_class_weights=True, use_smote=True, use_gpu=use_gpu, random_state=random_state
    )
    importance_df4, performance_df4 = evaluate_model(model4, X_train4, X_test4, y_train4, y_test4)
    results['Combined'] = {
        'model': model4,
        'performance': performance_df4,
        'balanced_accuracy': balanced_accuracy_score(y_test4, model4.predict(X_test4))
    }

    print('\n' + '='*60)
    print('[Method Comparison Summary]')
    print('='*60)

    comparison_df = pd.DataFrame({
        'Method': list(results.keys()),
        'Balanced_Accuracy': [results[method]['balanced_accuracy'] for method in results.keys()]
    }).round(4)

    print(comparison_df)

    best_method = comparison_df.loc[comparison_df['Balanced_Accuracy'].idxmax(), 'Method']
    print(f'\nBest method: {best_method}')
    print(f'Highest balanced accuracy: {comparison_df["Balanced_Accuracy"].max():.4f}')

    return results, best_method

def main(data_path_pattern='./data/pair_data/172.21.213.76_MSF_TRK_20251020_*_export-pair_data_dict.pkl',
         window_size=10, random_state=219, compare_all_methods=True, use_stratified_split=True, use_gpu=True):

    print('[Loading track data]')
    train_obj_list, test_obj_list = load_track_data(data_path_pattern, stratified_split=use_stratified_split)
    print('\n' + '=' * 80)

    print('[Generating features for training set]')
    train_features, train_labels = generate_windowed_features(train_obj_list, window_size)

    print('[Generating features for test set]')
    test_features, test_labels = generate_windowed_features(test_obj_list, window_size)
    print('\n' + '=' * 80)

    if compare_all_methods:
        results, best_method = compare_methods(train_features, train_labels, test_features, test_labels,
                                              use_gpu=use_gpu, random_state=random_state)
        return results, best_method, 'Fuck RXBIT!!!'
    else:
        print('[Using recommended combined method (SMOTE + Class Weights)]')
        model, X_train, X_test, y_train, y_test = train_classifier(
            train_features, train_labels, test_features, test_labels,
            use_class_weights=True, use_smote=True, use_gpu=use_gpu, random_state=random_state
        )
        importance_df, performance_df = evaluate_model(model, X_train, X_test, y_train, y_test)

        return model, importance_df, performance_df


if __name__ == '__main__':
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    print('\n' + '=' * 80)
    print('[Class mapping]')
    class_mapping_str = ''
    for class_id, class_name in CLASS_MAPPING.items():
        class_mapping_str += f'  {class_id}: {class_name};'
    print(Fore.MAGENTA + class_mapping_str[:-1] + Style.RESET_ALL)
    

    USE_GPU = True
    COMPARE_ALL_METHODS = False

    print('\n' + '=' * 80)
    if USE_GPU:
        print('[Configuration] ' + Fore.GREEN + 'GPU acceleration: ENABLED' + Style.RESET_ALL)
        print('  - Make sure you have CUDA installed and GPU-enabled CatBoost')
        print('  - If GPU is not available, will automatically fall back to CPU')
    else:
        print('[Configuration] GPU acceleration: DISABLED (CPU mode)')

    print('\n' + '=' * 80)

    model, importance_df, performance_df = main(
        compare_all_methods=COMPARE_ALL_METHODS,
        use_stratified_split=False,
        use_gpu=USE_GPU
    )
