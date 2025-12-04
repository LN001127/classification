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
    # if len(frame_numbers) < window_size + 5:
    #     return feature_list, label_list
    trk_pos_x = list()
    trk_pos_y = list()
    trk_velo_x = list()
    trk_velo_y = list()
    trk_acc_x = list()
    trk_acc_y = list()
    trk_size_x = list()
    trk_size_y = list()
    trk_rcs_dBm = list()
    trk_age = list()
    trk_tick = list()
    trk_lane = list()
    trk_peakdB = list()
    trk_crossFlag = list()
    trk_motionType = list()
    trk_confidence = list()

    det_ranges = list()
    det_speeds = list()
    det_azimuths = list()
    det_doppler_snr = list()
    det_peak_vals = list()
    det_vehicle_lengths = list()
    det_count_per_frame = list()

    det_rangeIdx = list()
    det_dopplerIdx = list()
    det_sinazimSNRLin = list()
    det_x = list()
    det_y = list()
    det_rcsdBsm = list()
    det_flag_radar_src = list()
    det_flag_canBeAssoed = list()

    for frame_num in frame_numbers:
        frame_data = window_data[frame_num]

        trk = frame_data['trk']
        det = frame_data['det']

        trk_pos_x.append(trk['x'])
        trk_pos_y.append(trk['y'])
        trk_velo_x.append(trk['xd'])
        trk_velo_y.append(trk['yd'])
        trk_acc_x.append(trk['xa'])
        trk_acc_y.append(trk['ya'])
        trk_size_x.append(trk['xSize'])
        trk_size_y.append(trk['ySize'])

        trk_rcs_dBm.append(trk['rcsD'])
        trk_age.append(trk['age'])
        trk_tick.append(trk['tick'])
        trk_lane.append(trk['lane'])
        trk_peakdB.append(trk['peakdB'])
        trk_crossFlag.append(trk['crossFlag'])
        trk_motionType.append(trk['motionType'])
        trk_confidence.append(trk['confidence'])

        if not det.empty:
            frame_det_ranges = det['range'].tolist()
            frame_det_speeds = det['speed'].tolist()
            frame_det_azimuths = det['sinAzim'].tolist()
            frame_det_snr = det['dopplerSNRdB'].tolist()
            frame_det_peak_vals = det['peakVal'].tolist()
            frame_det_vehicle_lengths = det['vehicleLength'].tolist()

            frame_det_rangeIdx = det['rangeIdx'].tolist()
            frame_det_dopplerIdx = det['dopplerIdx'].tolist()
            frame_det_sinazimSNRLin = det['sinAzimSNRLin'].tolist()
            frame_det_x = det['x'].tolist()
            frame_det_y = det['y'].tolist()
            frame_det_rcsdBsm = det['rcsdBsm'].tolist()
            frame_det_flag_radar_src = det['flag_radar_src'].tolist()
            frame_det_flag_canBeAssoed = det['flag_canBeAssoed'].tolist()

            det_ranges.extend(frame_det_ranges)
            det_speeds.extend(frame_det_speeds)
            det_azimuths.extend(frame_det_azimuths)
            det_doppler_snr.extend(frame_det_snr)
            det_peak_vals.extend(frame_det_peak_vals)
            det_vehicle_lengths.extend(frame_det_vehicle_lengths)
            det_count_per_frame.append(len(frame_det_ranges))

            det_rangeIdx.extend(frame_det_rangeIdx)
            det_dopplerIdx.extend(frame_det_dopplerIdx)
            det_sinazimSNRLin.extend(frame_det_sinazimSNRLin)
            det_x.extend(frame_det_x)
            det_y.extend(frame_det_y)
            det_rcsdBsm.extend(frame_det_rcsdBsm)
            det_flag_radar_src.extend(frame_det_flag_radar_src)
            det_flag_canBeAssoed.extend(frame_det_flag_canBeAssoed)
        else:
            det_count_per_frame.append(0)

    features['frame_span'] = max(frame_numbers) - min(frame_numbers) + 1

    trk_pos_x = np.array(trk_pos_x)
    trk_pos_y = np.array(trk_pos_y)
    trk_velo_x = np.array(trk_velo_x)
    trk_velo_y = np.array(trk_velo_y)
    trk_acc_x = np.array(trk_acc_x)
    trk_acc_y = np.array(trk_acc_y)
    trk_size_x = np.array(trk_size_x)
    trk_size_y = np.array(trk_size_y)

    trk_rcs_dBm = np.array(trk_rcs_dBm)
    trk_age = np.array(trk_age)
    trk_tick = np.array(trk_tick)   
    trk_lane = np.array(trk_lane)
    trk_peakdB = np.array(trk_peakdB)
    trk_crossFlag = np.array(trk_crossFlag)
    trk_motionType = np.array(trk_motionType)
    trk_confidence = np.array(trk_confidence)

    features['trk_x_mean'] = np.mean(trk_pos_x)
    features['trk_x_std'] = np.std(trk_pos_x)
    features['trk_x_min'] = np.min(trk_pos_x)
    features['trk_x_max'] = np.max(trk_pos_x)
    features['trk_x_range'] = np.max(trk_pos_x) - np.min(trk_pos_x)
    features['trk_x_start'] = trk_pos_x[0]
    features['trk_x_end'] = trk_pos_x[-1]
    features['trk_x_delta'] = trk_pos_x[-1] - trk_pos_x[0]

    features['trk_y_mean'] = np.mean(trk_pos_y)
    features['trk_y_std'] = np.std(trk_pos_y)
    features['trk_y_min'] = np.min(trk_pos_y)
    features['trk_y_max'] = np.max(trk_pos_y)
    features['trk_y_range'] = np.max(trk_pos_y) - np.min(trk_pos_y)
    features['trk_y_start'] = trk_pos_y[0]
    features['trk_y_end'] = trk_pos_y[-1]
    features['trk_y_delta'] = trk_pos_y[-1] - trk_pos_y[0]

    features['trk_vx_mean'] = np.mean(trk_velo_x)
    features['trk_vx_std'] = np.std(trk_velo_x)
    features['trk_vx_min'] = np.min(trk_velo_x)
    features['trk_vx_max'] = np.max(trk_velo_x)
    features['trk_vx_start'] = trk_velo_x[0]
    features['trk_vx_end'] = trk_velo_x[-1]

    features['trk_vy_mean'] = np.mean(trk_velo_y)
    features['trk_vy_std'] = np.std(trk_velo_y)
    features['trk_vy_min'] = np.min(trk_velo_y)
    features['trk_vy_max'] = np.max(trk_velo_y)
    features['trk_vy_start'] = trk_velo_y[0]
    features['trk_vy_end'] = trk_velo_y[-1]

    trk_speeds = np.sqrt(trk_velo_x**2 + trk_velo_y**2)
    features['trk_speed_mean'] = np.mean(trk_speeds)
    features['trk_speed_std'] = np.std(trk_speeds)
    features['trk_speed_max'] = np.max(trk_speeds)
    features['trk_speed_min'] = np.min(trk_speeds)
    features['trk_speed_start'] = trk_speeds[0]
    features['trk_speed_end'] = trk_speeds[-1]

    features['trk_ax_mean'] = np.mean(trk_acc_x)
    features['trk_ax_std'] = np.std(trk_acc_x)
    features['trk_ay_mean'] = np.mean(trk_acc_y)
    features['trk_ay_std'] = np.std(trk_acc_y)

    features['trk_size_x_mean'] = np.mean(trk_size_x)
    features['trk_size_x_std'] = np.std(trk_size_x)
    features['trk_size_y_mean'] = np.mean(trk_size_y)
    features['trk_size_y_std'] = np.std(trk_size_y)
    features['trk_size_area_mean'] = np.mean(trk_size_x * trk_size_y)
    features['trk_size_area_std'] = np.std(trk_size_x * trk_size_y)

    trajectory_distances = np.sqrt(np.diff(trk_pos_x)**2 + np.diff(trk_pos_y)**2)
    features['trajectory_length'] = np.sum(trajectory_distances)
    features['trajectory_mean_step'] = np.mean(trajectory_distances)
    features['trajectory_std_step'] = np.std(trajectory_distances)

    features['total_displacement'] = np.sqrt((trk_pos_x[-1] - trk_pos_x[0])**2 + (trk_pos_y[-1] - trk_pos_y[0])**2)

    features['trk_rcs_dBm_mean'] = np.mean(trk_rcs_dBm)
    features['trk_rcs_dBm_std'] = np.std(trk_rcs_dBm)
    features['trk_rcs_dBm_min'] = np.min(trk_rcs_dBm)
    features['trk_rcs_dBm_max'] = np.max(trk_rcs_dBm)
    features['trk_rcs_dBm_range'] = np.max(trk_rcs_dBm) - np.min(trk_rcs_dBm)
    features['trk_rcs_dBm_start'] = trk_rcs_dBm[0]
    features['trk_rcs_dBm_end'] = trk_rcs_dBm[-1]
    features['trk_rcs_dBm_delta'] = trk_rcs_dBm[-1] - trk_rcs_dBm[0]

    features['trk_age_mean'] = np.mean(trk_age)
    features['trk_age_std'] = np.std(trk_age)
    features['trk_age_min'] = np.min(trk_age)
    features['trk_age_max'] = np.max(trk_age)
    features['trk_age_range'] = np.max(trk_age) - np.min(trk_age)
    features['trk_age_start'] = trk_age[0]
    features['trk_age_end'] = trk_age[-1]
    features['trk_age_delta'] = trk_age[-1] - trk_age[0]

    features['trk_tick_mean'] = np.mean(trk_tick)
    features['trk_tick_std'] = np.std(trk_tick)
    features['trk_tick_min'] = np.min(trk_tick)
    features['trk_tick_max'] = np.max(trk_tick)
    features['trk_tick_range'] = np.max(trk_tick) - np.min(trk_tick)
    features['trk_tick_start'] = trk_tick[0]
    features['trk_tick_end'] = trk_tick[-1]
    features['trk_tick_delta'] = trk_tick[-1] - trk_tick[0]

    features['trk_lane_mean'] = np.mean(trk_lane)
    features['trk_lane_std'] = np.std(trk_lane)
    features['trk_lane_min'] = np.min(trk_lane)
    features['trk_lane_max'] = np.max(trk_lane)
    features['trk_lane_range'] = np.max(trk_lane) - np.min(trk_lane)
    features['trk_lane_start'] = trk_lane[0]
    features['trk_lane_end'] = trk_lane[-1]
    features['trk_lane_delta'] = trk_lane[-1] - trk_lane[0]

    features['trk_peakdB_mean'] = np.mean(trk_peakdB)
    features['trk_peakdB_std'] = np.std(trk_peakdB)
    features['trk_peakdB_min'] = np.min(trk_peakdB)
    features['trk_peakdB_max'] = np.max(trk_peakdB)
    features['trk_peakdB_range'] = np.max(trk_peakdB) - np.min(trk_peakdB)
    features['trk_peakdB_start'] = trk_peakdB[0]
    features['trk_peakdB_end'] = trk_peakdB[-1]
    features['trk_peakdB_delta'] = trk_peakdB[-1] - trk_peakdB[0]

    features['trk_crossFlag_sum'] = np.sum(trk_crossFlag)
    features['trk_crossFlag_mean'] = np.mean(trk_crossFlag)
    features['trk_crossFlag_std'] = np.std(trk_crossFlag)
    features['trk_crossFlag_min'] = np.min(trk_crossFlag)
    features['trk_crossFlag_max'] = np.max(trk_crossFlag)
    features['trk_crossFlag_range'] = np.max(trk_crossFlag) - np.min(trk_crossFlag)
    features['trk_crossFlag_start'] = trk_crossFlag[0]
    features['trk_crossFlag_end'] = trk_crossFlag[-1]
    features['trk_crossFlag_delta'] = trk_crossFlag[-1] - trk_crossFlag[0]

    features['trk_motionType_sum'] = np.sum(trk_motionType)
    features['trk_motionType_mean'] = np.mean(trk_motionType)
    features['trk_motionType_std'] = np.std(trk_motionType)
    features['trk_motionType_min'] = np.min(trk_motionType)
    features['trk_motionType_max'] = np.max(trk_motionType)
    features['trk_motionType_range'] = np.max(trk_motionType) - np.min(trk_motionType)
    features['trk_motionType_start'] = trk_motionType[0]
    features['trk_motionType_end'] = trk_motionType[-1]
    features['trk_motionType_delta'] = trk_motionType[-1] - trk_motionType[0]

    features['trk_confidence_mean'] = np.mean(trk_confidence)
    features['trk_confidence_std'] = np.std(trk_confidence)
    features['trk_confidence_min'] = np.min(trk_confidence)
    features['trk_confidence_max'] = np.max(trk_confidence)
    features['trk_confidence_range'] = np.max(trk_confidence) - np.min(trk_confidence)
    features['trk_confidence_start'] = trk_confidence[0]
    features['trk_confidence_end'] = trk_confidence[-1]
    features['trk_confidence_delta'] = trk_confidence[-1] - trk_confidence[0]

    if det_ranges:
        det_ranges = np.array(det_ranges)
        det_speeds = np.array(det_speeds)
        det_azimuths = np.array(det_azimuths)
        det_doppler_snr = np.array(det_doppler_snr)
        det_peak_vals = np.array(det_peak_vals)
        det_vehicle_lengths = np.array(det_vehicle_lengths)

        det_rangeIdx = np.array(det_rangeIdx)
        det_dopplerIdx = np.array(det_dopplerIdx)
        det_sinazimSNRLin = np.array(det_sinazimSNRLin)
        det_x = np.array(det_x)
        det_y = np.array(det_y)
        det_rcsdBsm = np.array(det_rcsdBsm)
        det_flag_radar_src = np.array(det_flag_radar_src)
        det_flag_canBeAssoed = np.array(det_flag_canBeAssoed)

        features['det_range_mean'] = np.mean(det_ranges)
        features['det_range_std'] = np.std(det_ranges)
        features['det_range_min'] = np.min(det_ranges)
        features['det_range_max'] = np.max(det_ranges)
        features['det_range_range'] = np.max(det_ranges) - np.min(det_ranges)

        features['det_speed_mean'] = np.mean(det_speeds)
        features['det_speed_std'] = np.std(det_speeds)
        features['det_speed_min'] = np.min(det_speeds)
        features['det_speed_max'] = np.max(det_speeds)
        features['det_speed_range'] = np.max(det_speeds) - np.min(det_speeds)

        features['det_azim_mean'] = np.mean(det_azimuths)
        features['det_azim_std'] = np.std(det_azimuths)
        features['det_azim_min'] = np.min(det_azimuths)
        features['det_azim_max'] = np.max(det_azimuths)
        features['det_azim_range'] = np.max(det_azimuths) - np.min(det_azimuths)

        features['det_snr_mean'] = np.mean(det_doppler_snr)
        features['det_snr_std'] = np.std(det_doppler_snr)
        features['det_snr_max'] = np.max(det_doppler_snr)
        features['det_snr_min'] = np.min(det_doppler_snr)
        features['det_snr_range'] = np.max(det_doppler_snr) - np.min(det_doppler_snr)

        features['det_peak_mean'] = np.mean(det_peak_vals)
        features['det_peak_std'] = np.std(det_peak_vals)
        features['det_peak_max'] = np.max(det_peak_vals)
        features['det_peak_min'] = np.min(det_peak_vals)
        features['det_peak_range'] = np.max(det_peak_vals) - np.min(det_peak_vals)

        features['det_length_mean'] = np.mean(det_vehicle_lengths)
        features['det_length_std'] = np.std(det_vehicle_lengths)
        features['det_length_max'] = np.max(det_vehicle_lengths)
        features['det_length_min'] = np.min(det_vehicle_lengths)
        features['det_length_range'] = np.max(det_vehicle_lengths) - np.min(det_vehicle_lengths)

        features['det_count_total'] = np.sum(det_count_per_frame)
        features['det_count_per_frame_mean'] = np.mean(det_count_per_frame)
        features['det_count_per_frame_std'] = np.std(det_count_per_frame)
        features['det_count_per_frame_max'] = np.max(det_count_per_frame)
        features['det_count_per_frame_range'] = np.max(det_count_per_frame) - np.min(det_count_per_frame)
    else:
        det_feature_keys = ['det_range_mean', 'det_range_std', 'det_range_min', 'det_range_max', 'det_range_range',
                           'det_speed_mean', 'det_speed_std', 'det_speed_min', 'det_speed_max', 'det_speed_range',
                           'det_azim_mean', 'det_azim_std', 'det_azim_min', 'det_azim_max', 'det_azim_range',
                           'det_snr_mean', 'det_snr_std', 'det_snr_max', 'det_snr_min', 'det_snr_range',
                           'det_peak_mean', 'det_peak_std', 'det_peak_max', 'det_peak_min', 'det_peak_range',
                           'det_length_mean', 'det_length_std', 'det_length_max', 'det_length_min', 'det_length_range',
                           'det_count_total', 'det_count_per_frame_mean', 'det_count_per_frame_std', 'det_count_per_frame_max', 'det_count_per_frame_range']
        for key in det_feature_keys:
            features[key] = 0

    return features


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
    if verbose: print(f'Successfully extracted {window_count} window samples with features')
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

    data_path = osp.join(data_dir, f'win-{window_size}_remap-{remap}_task-{task}{file_name}')

    if osp.exists(data_path):
        if verbose: 
            print('\n' + '=' * 80)
            print('[Loading classification data] ' + Fore.GREEN + 'Classification data found' + Style.RESET_ALL)
        train_features, train_labels, test_features, test_labels = pickle.load(open(data_path, 'rb'))
    else:
        print('\n' + '=' * 80)
        print('[Generating classification data] ' + Fore.RED + 'Classification data not found' + Style.RESET_ALL)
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

        print(Fore.GREEN + '\nClassification data saved' + Style.RESET_ALL + f' -> {data_path}'.replace('\\', '/'))

    return train_features, train_labels, test_features, test_labels


if __name__ == '__main__':
    train_features, train_labels, test_features, test_labels = load_classification_data()
