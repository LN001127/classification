import glob
import pickle
import multiprocessing
import os

import os.path as osp
import numpy as np

from tqdm import tqdm
from collections import Counter
from typing import Literal
from sklearn.model_selection import train_test_split
from colorama import init, Fore, Style


init(autoreset=True)

TQDM_BAR_FORMAT = f'{{l_bar}}{Fore.CYAN}{{bar}}{Style.RESET_ALL}{{r_bar}}'


TRK_FEATURE_LIST = [
    # 'trackId',
    'x',
    'y',
    'xd',
    'yd',
    'xa',
    'ya',
    'xSize',
    'ySize',
    'rcsD',
    'age',
    'tick',
    'lane',
    'peakdB',
    # 'TargetClass',
    'crossFlag',
    'motionType',
    'confidence',
    # 'frame_number'
]

DET_FEATURE_LIST = [
    'rangeIdx',
    'dopplerIdx',
    'range',
    'speed',
    'sinAzim',
    'dopplerSNRdB',
    'sinAzimSNRLin',
    'x',
    'y',
    'peakVal',
    'vehicleLength',
    'vehicleLengthHalfMax',
    'rcsdBsm',
    # 'isRangePeak',
    # 'isDopplerPeak',
    # 'isAnglePeak',
    # 'isRangeAmpValid',
    'flag_radar_src',
    # 'flag_assoed_track',
    'flag_canBeAssoed',
    # 'flag_canBeNew',
    # 'flag_boxType',
    # 'flag_bigCarDelete',
    # 'flag_highSNR',
    # 'flag_static',
    # 'assoMeasIdx',
    # 'det2TrkId',
    # 'det2ExtTrkId',
    # 'frame_number'
]


def load_track_data(pair_data_dict_list, 
                    remap: Literal['binary', 'multi-class'] = 'multi-class',
                    stratified_split: bool = False, 
                    test_size: float = 0.2,
                    test_file_idx: list = [1],
                    verbose: bool = False):

    def remap_category(category, remap):
        if remap == 'binary':
            if category in {1, 2, 3, 6}:
                return 1
            else:
                return 0
        elif remap == 'multi-class':
            return category

    all_obj_list = list()

    for idx, pair_data_dict_path in enumerate(pair_data_dict_list):
        pair_data_dict = pickle.load(open(pair_data_dict_path, 'rb'))
        current_obj_list = list()

        for trk_id, trk_data in tqdm(pair_data_dict.items(),
                                     desc=Fore.CYAN + f'Loading {osp.basename(pair_data_dict_path)}',
                                     bar_format=TQDM_BAR_FORMAT):
            original_category = trk_data['category']
            remapped_category = remap_category(original_category, remap)

            current_obj_list.append({
                'trk_category': remapped_category,
                'trk_data': trk_data['trk']
            })

        all_obj_list.extend(current_obj_list)
        if verbose: print(f'Loaded {len(current_obj_list)} objects from file {idx+1}')

    if verbose: print(f'Total objects loaded: {len(all_obj_list)}')

    if stratified_split:
        categories = [obj['trk_category'] for obj in all_obj_list]
        category_counts = Counter(categories)
        if verbose: print(f'Class distribution in full dataset: {dict(category_counts)}')

        min_samples = 2
        valid_categories = {cat for cat, count in category_counts.items() if count >= min_samples}

        if len(valid_categories) < len(category_counts):
            if verbose: print(f'Filtering out classes with < {min_samples} samples')

            filtered_obj_list = [obj for obj in all_obj_list if obj['trk_category'] in valid_categories]
            filtered_categories = [obj['trk_category'] for obj in filtered_obj_list]
            if verbose: print(f'Filtered dataset size: {len(filtered_obj_list)}')
        else:
            filtered_obj_list = all_obj_list
            filtered_categories = categories

        train_obj_list, test_obj_list = train_test_split(
            filtered_obj_list,
            test_size=test_size,
            random_state=219,
            stratify=filtered_categories
        )

        if verbose: print(f'Training set: {len(train_obj_list)} objects')
        if verbose: print(f'Test set: {len(test_obj_list)} objects')

        train_categories = [obj['trk_category'] for obj in train_obj_list]
        test_categories = [obj['trk_category'] for obj in test_obj_list]

        if verbose: print(f'Training set class distribution: {dict(Counter(train_categories))}')
        if verbose: print(f'Test set class distribution: {dict(Counter(test_categories))}')

    else:
        train_obj_list = list()
        test_obj_list = list()

        for idx, pair_data_dict_path in enumerate(pair_data_dict_list):
            pair_data_dict = pickle.load(open(pair_data_dict_path, 'rb'))
            current_obj_list = list()

            for trk_id, trk_data in pair_data_dict.items():
                original_category = trk_data['category']
                remapped_category = remap_category(original_category, remap)
                current_obj_list.append({
                    'trk_category': remapped_category,
                    'trk_data': trk_data['trk']
                })

            if idx not in test_file_idx:
                train_obj_list.extend(current_obj_list)
                if verbose: print(f'Added {len(current_obj_list)} objects to training set from file {idx}')
            else:
                test_obj_list.extend(current_obj_list)
                if verbose: print(f'Added {len(current_obj_list)} objects to test set from file {idx}')

    return train_obj_list, test_obj_list


def extract_features_from_window(window_data, window_size=8):
    features = dict()

    frame_numbers = sorted(window_data.keys())

    if len(frame_numbers) != window_size:
        return None
    
    # 提取8帧的trk数据点
    trk_window_list = []
    for frame in frame_numbers:
        trk = window_data[frame]['trk']
        trk_features = np.array([
            trk['x'], trk['y'], trk['xd'], trk['yd'], trk['xa'], trk['ya'], 
            trk['xSize'], trk['ySize'], trk['rcsD'], trk['age'], trk['tick'], 
            trk['lane'], trk['peakdB'], trk['crossFlag'], trk['motionType'], trk['confidence']
        ], dtype=np.float32)
        trk_window_list.append(trk_features)
    
    trk_window = np.stack(trk_window_list, axis=0)  # shape: (8, 16)

    det_window = []
    for frame in frame_numbers:
        det = window_data[frame]['det']
        if not det.empty:
            # 提取det特征，shape: (num_dets, 15)
            det_features = np.array([
                det['rangeIdx'].values, det['dopplerIdx'].values, det['range'].values,
                det['speed'].values, det['sinAzim'].values, det['dopplerSNRdB'].values,
                det['sinAzimSNRLin'].values, det['x'].values, det['y'].values,
                det['peakVal'].values, det['vehicleLength'].values, det['vehicleLengthHalfMax'].values,
                det['rcsdBsm'].values, det['flag_radar_src'].values, det['flag_canBeAssoed'].values
            ], dtype=np.float32).T  # shape为 (num_dets, 15)
            det_window.append(det_features)
        else:
            # 如果该帧没有det点，添加空的array
            det_window.append(np.empty((0, 15), dtype=np.float32))

    return {'trk_window': trk_window, 'det_window': det_window}


def process_object_windows(args):
    obj, window_size, task, down_edge_distance, up_edge_distance = args
    feature_list = list()
    label_list = list()
    trk_data = obj['trk_data']
    category = obj['trk_category']

    frame_numbers = sorted(trk_data.keys())

    if len(frame_numbers) < window_size + 5:
        return feature_list, label_list

    for i in range(len(frame_numbers) - window_size + 1):
        window_frames = frame_numbers[i:i + window_size]
        window_data = {frame: trk_data[frame] for frame in window_frames}

        features = extract_features_from_window(window_data, window_size)
        if features is not None:
            feature_list.append(features)
            label_list.append(category)

    return feature_list, label_list


def generate_windowed_features(trk_obj_list, 
                               window_size: int = 8,
                               task: Literal['rca', 'cca', 'whole'] = 'whole',
                               down_edge_distance: int = 60,
                               up_edge_distance: int = 150,
                               verbose: bool = False):
    feature_list = list()
    label_list = list()

    args_list = [(obj, window_size, task, down_edge_distance, up_edge_distance) for obj in trk_obj_list]

    with multiprocessing.Pool() as pool:
        with tqdm(total=len(args_list),
                  desc=Fore.CYAN + 'Processing objects',
                  bar_format=TQDM_BAR_FORMAT) as pbar:
            for features, labels in pool.imap_unordered(process_object_windows, args_list):
                feature_list.extend(features)
                label_list.extend(labels)
                pbar.update(1)

    window_count = len(feature_list)
    if verbose: print(f'Successfully extracted {window_count} window samples with point-based features (8 frames of trk and det points)')
    if trk_obj_list:
        if verbose: print(f'Average samples per target: {window_count/len(trk_obj_list):.1f} samples')
    else:
        if verbose: print('Average samples per target: 0.0 samples')

    return feature_list, label_list


def load_classification_data(data_dir: str = './data/classification_data',
                             data_path_pattern: str = './data/pair_data_mobile/*_export-pair_data_mobile_dict_mobile.pkl',
                             window_size: int = 8,
                             remap: Literal['binary', 'multi-class'] = 'multi-class',
                             task: Literal['rca', 'cca', 'whole'] = 'whole',
                             down_edge_distance: int = 60,
                             up_edge_distance: int = 150,
                             stratified_split: bool = False, 
                             test_size: float = 0.2,
                             test_file_idx: list = [1],
                             verbose: bool = True):
    
    assert task in {'rca', 'cca', 'whole'}, 'Invalid task'
    assert remap in {'binary', 'multi-class'}, 'Invalid remap'
   
    # 将相对路径转换为绝对路径，基于当前工作目录
    if not osp.isabs(data_path_pattern):
        # 如果路径模式是相对路径，转换为绝对路径
        abs_data_path_pattern = osp.abspath(data_path_pattern)
    else:
        abs_data_path_pattern = data_path_pattern
    
    pair_data_dict_list = sorted(glob.glob(abs_data_path_pattern))
    print(">>> In load_classification_data, found files:", len(pair_data_dict_list))
    for idx, p in enumerate(pair_data_dict_list):
        print(f"   [{idx}] {p}")
    
    # 改进错误处理：提供详细的错误信息
    if len(pair_data_dict_list) == 0:
        raise FileNotFoundError(
            f'No files found matching pattern: {data_path_pattern}\n'
            f'Absolute pattern: {abs_data_path_pattern}\n'
            f'Current working directory: {os.getcwd()}\n'
            f'Please check the data_path_pattern parameter and ensure files exist.'
        )
    
    invalid_indices = [idx for idx in test_file_idx if idx >= len(pair_data_dict_list)]
    if invalid_indices:
        raise ValueError(
            f'Test file indices {invalid_indices} are out of range.\n'
            f'Found {len(pair_data_dict_list)} files (valid indices: 0 to {len(pair_data_dict_list)-1}).\n'
            f'Requested test_file_idx: {test_file_idx}.\n'
            f'Please adjust test_file_idx to use valid indices.'
        )

    # Convert test_file_idx list to string format for filename
    test_idx_str = '-'.join(map(str, test_file_idx))
    
    file_name = str()
    if task == 'whole' and stratified_split:
        file_name = f'_split-{stratified_split}_size-{test_size}.pkl'
    elif task == 'whole' and not stratified_split:
        file_name = f'_test-{test_idx_str}.pkl'
    elif task == 'rca' and stratified_split:
        file_name = f'_downedge-{down_edge_distance}_upedge-{up_edge_distance}_split-{stratified_split}_size-{test_size}.pkl'
    elif task == 'rca' and not stratified_split:
        file_name = f'_downedge-{down_edge_distance}_upedge-{up_edge_distance}_test-{test_idx_str}.pkl'
    elif task == 'cca' and stratified_split:
        file_name = f'_downedge-{down_edge_distance}_split-{stratified_split}_size-{test_size}.pkl'
    elif task == 'cca' and not stratified_split:
        file_name = f'_downedge-{down_edge_distance}_test-{test_idx_str}.pkl'

    # 添加point-based标识，以区分统计特征数据
    data_path = osp.join(data_dir, f'win-{window_size}_remap-{remap}_task-{task}_pointbased{file_name}')

    if osp.exists(data_path):
        if verbose: 
            print('\n' + '=' * 80)
            print('[Loading point-based classification data] ' + Fore.GREEN + 'Data found' + Style.RESET_ALL)
        train_features, train_labels, test_features, test_labels = pickle.load(open(data_path, 'rb'))
    else:
        print('\n' + '=' * 80)
        print('[Generating point-based classification data] ' + Fore.RED + 'Data not found' + Style.RESET_ALL)
        print('[Note] Extracting raw trk and det points for Point-Based Radar Processing')
        train_obj_list, test_obj_list = load_track_data(pair_data_dict_list, remap, stratified_split, test_size, test_file_idx, verbose=True)
        print('\n' + '=' * 80)

        print('[Generating features for training set]')
        train_features, train_labels = generate_windowed_features(
            train_obj_list, 
            window_size, 
            task, 
            down_edge_distance, 
            up_edge_distance, 
            verbose=True
        )

        print('\n[Generating features for test set]')
        test_features, test_labels = generate_windowed_features(
            test_obj_list, 
            window_size, 
            task, 
            down_edge_distance, 
            up_edge_distance, 
            verbose=True
        )

        pickle.dump(
            (
                train_features,
                train_labels,
                test_features,
                test_labels
            ),
            open(data_path, 'wb')
        )

        print(Fore.GREEN + '\nPoint-based classification data saved' + Style.RESET_ALL + f' -> {data_path}'.replace('\\', '/'))

    return train_features, train_labels, test_features, test_labels


if __name__ == '__main__':
    train_features, train_labels, test_features, test_labels = load_classification_data()
