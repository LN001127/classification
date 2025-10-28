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
import multiprocessing
from datetime import datetime
from pathlib import Path
import sys
import re

from colorama import init, Fore, Style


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


# Suppress the UndefinedMetricWarning
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

init(autoreset=True)

TQDM_BAR_FORMAT = f'{{l_bar}}{Fore.CYAN}{{bar}}{Style.RESET_ALL}{{r_bar}}'

# CLASS_MAPPING = {
#     0: 'Non-Motor Vehicle',
#     1: 'Motor Vehicle'
# }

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
}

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


def remap_category(category):
    return category

    motor_vehicle_classes = {1, 2, 3, 6}
    if category in motor_vehicle_classes:
        return 1  # Motor Vehicle
    else:
        return 0  # Non-Motor Vehicle


def extract_features_from_window(window_data, window_size=8):
    features = dict()

    frame_numbers = sorted(window_data.keys())

    if len(frame_numbers) != window_size:
        return None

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


def load_track_data(data_path_pattern, stratified_split=True):
    # pair_data_dict_list = sorted(glob.glob(data_path_pattern))
    # pair_data_dict_list.extend(pair_data_dict_list)

    data_path_pattern = './data/pair_data/172.21.213.76_MSF_TRK_*_export-pair_data_dict.pkl'
    pair_data_dict_list = sorted(glob.glob(data_path_pattern))
    all_obj_list = list()

    for idx, pair_data_dict_path in enumerate(pair_data_dict_list):
        pair_data_dict = pickle.load(open(pair_data_dict_path, 'rb'))
        current_obj_list = list()

        for trk_id, trk_data in tqdm(pair_data_dict.items(),
                                     desc=Fore.CYAN + f'Loading {osp.basename(pair_data_dict_path)}',
                                     bar_format=TQDM_BAR_FORMAT):
            original_category = trk_data['category']
            remapped_category = remap_category(original_category)

            current_obj_list.append({
                'trk_category': remapped_category,
                'trk_data': trk_data['trk']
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
        train_obj_list = list()
        test_obj_list = list()

        for idx, pair_data_dict_path in enumerate(pair_data_dict_list):
            pair_data_dict = pickle.load(open(pair_data_dict_path, 'rb'))
            current_obj_list = list()

            for trk_id, trk_data in pair_data_dict.items():
                original_category = trk_data['category']
                remapped_category = remap_category(original_category)
                current_obj_list.append({
                    'trk_category': remapped_category,
                    'trk_data': trk_data['trk']
                })

            if idx != 1:
                train_obj_list.extend(current_obj_list)
                print(f'Added {len(current_obj_list)} objects to training set from file {idx}')
            else:
                test_obj_list.extend(current_obj_list)
                print(f'Added {len(current_obj_list)} objects to test set from file {idx}')

    return train_obj_list, test_obj_list


def process_object_windows(args):
    obj, window_size = args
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


def generate_windowed_features(trk_obj_list, window_size=8):
    feature_list = list()
    label_list = list()

    args_list = [(obj, window_size) for obj in trk_obj_list]

    with multiprocessing.Pool() as pool:
        with tqdm(total=len(args_list),
                  desc=Fore.CYAN + 'Processing objects',
                  bar_format=TQDM_BAR_FORMAT) as pbar:
            for features, labels in pool.imap_unordered(process_object_windows, args_list):
                feature_list.extend(features)
                label_list.extend(labels)
                pbar.update(1)

    window_count = len(feature_list)
    print(f'Successfully extracted {window_count} window samples with features')
    if trk_obj_list:
        print(f'Average samples per target: {window_count/len(trk_obj_list):.1f} samples')
    else:
        print('Average samples per target: 0.0 samples')


    return feature_list, label_list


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
    
    train_dir = osp.join(output_dir, 'catboost_infos')
    os.makedirs(train_dir, exist_ok=True)
    catboost_params['train_dir'] = str(train_dir)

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
    top_features = importance_df.head(20)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Feature Importance')
    plt.title('Top 20 Most Important Features')
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()

    return importance_df, performance_df


def compare_methods(train_features, train_labels, test_features, test_labels, output_dir, use_gpu=True, random_state=219):
    results = {}

    print('\n' + '='*60)
    print('[Comparing different methods for handling class imbalance]')
    print('='*60)

    print('\n[Method 1: Baseline (No special handling)]')
    model1, X_train1, X_test1, y_train1, y_test1 = train_classifier(
        train_features, train_labels, test_features, test_labels,
        output_dir=output_dir / 'baseline',
        use_class_weights=False, use_smote=False, use_gpu=use_gpu, random_state=random_state
    )
    (output_dir / 'baseline').mkdir(parents=True, exist_ok=True)
    importance_df1, performance_df1 = evaluate_model(model1, X_train1, X_test1, y_train1, y_test1, output_dir / 'baseline')
    results['Baseline'] = {
        'model': model1,
        'performance': performance_df1,
        'balanced_accuracy': balanced_accuracy_score(y_test1, model1.predict(X_test1))
    }

    print('\n' + '='*60)
    print('[Method 2: CatBoost Auto Class Weights Only]')
    model2, X_train2, X_test2, y_train2, y_test2 = train_classifier(
        train_features, train_labels, test_features, test_labels,
        output_dir=output_dir / 'class_weights',
        use_class_weights=True, use_smote=False, use_gpu=use_gpu, random_state=random_state
    )
    (output_dir / 'class_weights').mkdir(parents=True, exist_ok=True)
    importance_df2, performance_df2 = evaluate_model(model2, X_train2, X_test2, y_train2, y_test2, output_dir / 'class_weights')
    results['Class_Weights'] = {
        'model': model2,
        'performance': performance_df2,
        'balanced_accuracy': balanced_accuracy_score(y_test2, model2.predict(X_test2))
    }

    print('\n' + '='*60)
    print('[Method 3: SMOTE Augmentation Only]')
    model3, X_train3, X_test3, y_train3, y_test3 = train_classifier(
        train_features, train_labels, test_features, test_labels,
        output_dir=output_dir / 'smote',
        use_class_weights=False, use_smote=True, use_gpu=use_gpu, random_state=random_state
    )
    (output_dir / 'smote').mkdir(parents=True, exist_ok=True)
    importance_df3, performance_df3 = evaluate_model(model3, X_train3, X_test3, y_train3, y_test3, output_dir / 'smote')
    results['SMOTE'] = {
        'model': model3,
        'performance': performance_df3,
        'balanced_accuracy': balanced_accuracy_score(y_test3, model3.predict(X_test3))
    }

    print('\n' + '='*60)
    print('[Method 4: Combined (SMOTE + Class Weights)]')
    model4, X_train4, X_test4, y_train4, y_test4 = train_classifier(
        train_features, train_labels, test_features, test_labels,
        output_dir=output_dir / 'combined',
        use_class_weights=True, use_smote=True, use_gpu=use_gpu, random_state=random_state
    )
    (output_dir / 'combined').mkdir(parents=True, exist_ok=True)
    importance_df4, performance_df4 = evaluate_model(model4, X_train4, X_test4, y_train4, y_test4, output_dir / 'combined')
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
         output_dir=None, window_size=20, random_state=219, compare_all_methods=True, use_stratified_split=True, use_gpu=True):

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
                                              output_dir=output_dir, use_gpu=use_gpu, random_state=random_state)
        return results, best_method, '!!!'
    else:
        print('[Using recommended combined method (SMOTE + Class Weights)]')
        model, X_train, X_test, y_train, y_test = train_classifier(
            train_features, train_labels, test_features, test_labels,
            output_dir=output_dir,
            use_class_weights=True, use_smote=True, use_gpu=use_gpu, random_state=random_state
        )
        importance_df, performance_df = evaluate_model(model, X_train, X_test, y_train, y_test, output_dir=output_dir)

        return model, importance_df, performance_df


if __name__ == '__main__':

    output_dir = Path('results/checkpoints') / datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    log_file_path = output_dir / 'run.log'
    original_stdout = sys.stdout

    try:
        sys.stdout = Logger(str(log_file_path), original_stdout)
        
        print('\n' + '=' * 80)
        print(f'[Output directory]')
        print(Fore.MAGENTA + f'{output_dir}' + Style.RESET_ALL)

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
            print('[Configuration] ' + Fore.RED + 'GPU acceleration: DISABLED (CPU mode)' + Style.RESET_ALL)

        print('\n' + '=' * 80)

        model, importance_df, performance_df = main(
            output_dir=output_dir,
            compare_all_methods=COMPARE_ALL_METHODS,
            use_stratified_split=False,
            use_gpu=USE_GPU
        )
    finally:
        sys.stdout.log.close()
        sys.stdout = original_stdout
