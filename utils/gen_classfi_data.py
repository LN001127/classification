import os
import os.path as osp
import pickle
import glob
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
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
    pair_data_dict_list = glob.glob(data_path_pattern)
    trk_obj_list = []

    for pair_data_dict_path in pair_data_dict_list:
        pair_data_dict = pickle.load(open(pair_data_dict_path, 'rb'))

        for trk_id, trk_data in tqdm(pair_data_dict.items(), desc=f'Loading {osp.basename(pair_data_dict_path)}'):
            trk_category = trk_data['category']
            trk_data = trk_data['trk']

            trk_obj_list.append({
                'trk_category': trk_category,
                'trk_data': trk_data
            })

    print(f'Loaded {len(trk_obj_list)} target objects')

    return trk_obj_list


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


def train_classifier(features, labels, test_size=0.2, random_state=42):
    df = pd.DataFrame(features)
    labels = np.array(labels)
    
    print(f'Feature matrix shape: {df.shape}')
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    print(f'Label distribution: {dict(zip(unique_labels, label_counts))}')
    
    X_train, X_test, y_train, y_test = train_test_split(
        df, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    
    print('Starting CatBoost classifier training...')
    model = CatBoostClassifier(
        iterations=2000,
        depth=6,
        learning_rate=0.1,
        loss_function='MultiClass',
        random_seed=random_state,
        verbose=100
    )
    
    model.fit(X_train, y_train, eval_set=(X_test, y_test), use_best_model=True)
    
    return model, X_train, X_test, y_train, y_test


def evaluate_model(model, X_train, X_test, y_train, y_test):
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    
    print(f'Training accuracy: {train_accuracy:.4f}')
    print(f'Testing accuracy: {test_accuracy:.4f}')
    
    print('\nClassification report:')
    print(classification_report(y_test, y_pred_test))
    
    print('\nConfusion matrix:')
    print(confusion_matrix(y_test, y_pred_test))
    
    feature_importance = model.get_feature_importance()
    feature_names = X_train.columns
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    print('\nFeature importance (Top 15):')
    print(importance_df.head(15))
    
    return importance_df


def main(data_path_pattern='./data/pair_data/172.21.213.76_MSF_TRK_20251016_*_export-pair_data_dict.pkl', 
         window_size=8, test_size=0.4, random_state=219):
    
    trk_obj_list = load_track_data(data_path_pattern)
    
    feature_list, label_list = generate_windowed_features(trk_obj_list, window_size)
    
    model, X_train, X_test, y_train, y_test = train_classifier(feature_list, label_list, test_size, random_state)
    
    importance_df = evaluate_model(model, X_train, X_test, y_train, y_test)
    
    return model, importance_df


if __name__ == '__main__':
    main()
