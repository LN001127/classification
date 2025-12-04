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

from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek

from tqdm import tqdm
from colorama import init, Fore, Style
from collections import Counter
from pathlib import Path
from datetime import datetime
from catboost import CatBoostClassifier 
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, balanced_accuracy_score
from sklearn.exceptions import UndefinedMetricWarning

from gen_classification_data import load_classification_data


warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

init(autoreset=True)

TQDM_BAR_FORMAT = f'{{l_bar}}{Fore.CYAN}{{bar}}{Style.RESET_ALL}{{r_bar}}'


class Logger(object):

    def __init__(self, filename='default.log', stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, 'w', encoding='utf-8')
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


def analyze_class_distribution(labels, title='Class Distribution'):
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
                     output_dir,
                     use_class_weights=True, use_smote=True, use_gpu=True, random_state=219):
    X_train = pd.DataFrame(train_features)
    y_train = np.array(train_labels)
    X_test = pd.DataFrame(test_features)
    y_test = np.array(test_labels)

    print(f'Training feature matrix shape: {X_train.shape}')
    print(f'Test feature matrix shape: {X_test.shape}')

    train_dist = analyze_class_distribution(y_train, 'Training set distribution')
    test_dist = analyze_class_distribution(y_test, 'Test set distribution')

    if use_smote:
        X_train_resampled, y_train_resampled = apply_smote_sampling(X_train, y_train, random_state=random_state)
        analyze_class_distribution(y_train_resampled, 'Training set after SMOTE')
    else:
        X_train_resampled, y_train_resampled = X_train, y_train

    print('\n' + '=' * 80)
    print('[Loading CatBoost configuration]')
    config_path = './cat_config.yaml'
    try:
        with open(config_path, 'r') as f:
            catboost_params = yaml.safe_load(f)
        print(Fore.GREEN + f'Successfully loaded model configuration from {config_path}')
    except FileNotFoundError:
        print(Fore.RED + f'Error: Configuration file not found at {config_path}. Using default parameters.')
        catboost_params = {
            'iterations': 5000, 'depth': 10, 'learning_rate': 0.01, 'loss_function': 'MultiClass',
            'random_seed': random_state, 'verbose': 100, 'early_stopping_rounds': 1000,
            'border_count': 254, 'feature_border_type': 'GreedyLogSum',
            'bootstrap_type': 'Bayesian', 'bagging_temperature': 0.5, 'l2_leaf_reg': 6,
            'random_strength': 2
        }

    if use_gpu:
        catboost_params['task_type'] = 'GPU'
        if 'devices' not in catboost_params:
             catboost_params['devices'] = '0'
        # GPU 模式下，rsm 只在 pairwise 模式支持，MultiClass 模式下需要移除
        catboost_params.pop('rsm', None)
    else:
        catboost_params['task_type'] = 'CPU'
        catboost_params.pop('devices', None)
        catboost_params['thread_count'] = -1
        # CPU 模式下可以使用 rsm
        if 'rsm' not in catboost_params:
            catboost_params['rsm'] = 0.9
    
    # 创建 train_dir 和 tmp 子目录，确保 CatBoost 可以写入临时文件
    train_dir = osp.abspath(osp.join(str(output_dir), 'catboost_infos'))
    tmp_dir = osp.join(train_dir, 'tmp')
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)
    catboost_params['train_dir'] = train_dir
    
    # 设置环境变量，让 CatBoost 使用指定的临时目录
    original_tmpdir = os.environ.get('TMPDIR') or os.environ.get('TMP') or os.environ.get('TEMP')
    os.environ['TMPDIR'] = tmp_dir
    os.environ['TMP'] = tmp_dir
    os.environ['TEMP'] = tmp_dir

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
    
    # 保存当前工作目录，切换到 train_dir，避免路径问题
    original_cwd = os.getcwd()
    try:
        os.chdir(train_dir)
        model = CatBoostClassifier(**catboost_params)
        model.fit(
            X_train_resampled,
            y_train_resampled,
            eval_set=(X_test, y_test),
            use_best_model=True
        )
    finally:
        # 恢复原始工作目录和环境变量
        os.chdir(original_cwd)
        if original_tmpdir:
            os.environ['TMPDIR'] = original_tmpdir
            os.environ['TMP'] = original_tmpdir
            os.environ['TEMP'] = original_tmpdir
        else:
            os.environ.pop('TMPDIR', None)
            os.environ.pop('TMP', None)
            os.environ.pop('TEMP', None)

    catboost_params.pop('train_dir', None)
    with open(output_dir / 'cat_config.yaml', 'w') as f:
        yaml.dump(catboost_params, f, default_flow_style=False)
    print('\n' + Fore.GREEN + f'Saved model configuration to {output_dir / "cat_config.yaml"}' + Style.RESET_ALL)

    return model, X_train_resampled, X_test, y_train_resampled, y_test



def evaluate_model(model, X_train, X_test, y_train, y_test, output_dir):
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

    all_labels_numeric = sorted(np.unique(np.concatenate([y_test, y_pred_test.flatten()])))
    all_labels_text = [CLASS_MAPPING.get(label, f'Unknown_{label}') for label in all_labels_numeric]

    print('\n=== Classification Report ===')
    print(classification_report(y_test, y_pred_test, labels=all_labels_numeric, target_names=all_labels_text, digits=4, zero_division=0))

    print('\n=== Confusion Matrix ===')
    cm = confusion_matrix(y_test, y_pred_test, labels=all_labels_numeric)
    print(cm)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=all_labels_text, yticklabels=all_labels_text)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()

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

    feature_importance = model.get_feature_importance()
    feature_names = X_train.columns
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)

    print('\n=== Feature Importance (Top 15) ===')
    print(importance_df.head(15))

    importance_df.to_csv(output_dir / 'feature_importance.csv', index=False, encoding='utf-8-sig')

    plt.figure(figsize=(12, 8))
    top_features = importance_df.head(50)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Feature Importance')
    plt.title('Top 50 Most Important Features')
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()

    return importance_df, performance_df







if __name__ == '__main__':
    # 获取脚本所在目录的父目录（项目根目录）
    script_dir = osp.dirname(osp.abspath(__file__))
    project_root = osp.dirname(script_dir) if osp.basename(script_dir) == 'utils' else script_dir

    parser = argparse.ArgumentParser(description='Train classification model')

    parser.add_argument('--data-dir', type=str, default=osp.join(project_root, 'data', 'classification_data'), help='Data root directory')
    parser.add_argument('--data-path-pattern', type=str, default=osp.join(project_root, 'data', 'pair_data_mobile', '*_export-pair_data_mobile_dict_mobile.pkl'), help='Data path pattern (default: mobile radar data)')
    parser.add_argument('--output-dir', type=str, default=osp.join(project_root, 'results', 'checkpoints'), help='Output directory')

    parser.add_argument('--use-gpu', action='store_true', default=True, help='Use GPU')
    parser.add_argument('--use-stratified-split', action='store_false', default=False, help='Use stratified split')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test size (only used with stratified split)')
    parser.add_argument('--test-file-idx', type=int, nargs='+', default=[1], help='Test file indices: [1] means file index 1 is test set, others are training set')

    parser.add_argument('--window-size', type=int, default=8, help='Window size')
    parser.add_argument('--remap', type=str, default='multi-class' , choices=['binary', 'multi-class'], help='Remap')
    parser.add_argument('--task', type=str, default='whole', choices=['rca', 'cca', 'whole'], help='Task')
    parser.add_argument('--down-edge-distance', type=int, default=60, help='Down edge distance')
    parser.add_argument('--up-edge-distance', type=int, default=150, help='Up edge distance')

    parser.add_argument('--use-class-weights', action='store_true', default=True, help='Use class weights')
    parser.add_argument('--use-smote', action='store_true', default=True, help='Use SMOTE')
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
        if args.use_gpu:
            print('[GPU Acceleration] ' + Fore.GREEN + 'GPU acceleration: ENABLED' + Style.RESET_ALL)
            print('  - Make sure you have CUDA installed and GPU-enabled CatBoost')
            print('  - If GPU is not available, will automatically fall back to CPU')
        else:
            print('[GPU Acceleration] ' + Fore.RED + 'GPU acceleration: DISABLED (CPU mode)' + Style.RESET_ALL)

        print('\n' + '=' * 80)
        print('[Data Source] ' + Fore.GREEN + 'Using Mobile Radar Data (pair_data_mobile)' + Style.RESET_ALL)
        print(f'  - Test file indices: {args.test_file_idx}')
        print(f'  - Training set: all files except indices {args.test_file_idx}')
        print(f'  - Test set: files at indices {args.test_file_idx}')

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

        model, X_train, X_test, y_train, y_test = train_classifier(
            train_features=train_features,
            train_labels=train_labels,
            test_features=test_features,
            test_labels=test_labels,
            output_dir=output_dir,
            use_class_weights=args.use_class_weights,
            use_smote=args.use_smote,
            use_gpu=args.use_gpu,
            random_state=args.random_state,
        )

        evaluate_model(
            model=model,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            output_dir=output_dir,
        )
        
    finally:
        sys.stdout.log.close()
        sys.stdout = original_stdout
