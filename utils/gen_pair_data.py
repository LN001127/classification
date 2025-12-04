import pickle
import glob
import chardet
import pandas as pd
import os.path as osp

from tqdm import tqdm


if __name__ == '__main__':

    intersection = 'yizhuang'  # 'linyi'

    if intersection == 'yizhuang':
        label_file_pattern = './labels/*_yizhuang/*.csv'
        label_file_path_list = glob.glob(label_file_pattern, recursive=True)
    
    elif intersection == 'linyi':
        label_file_pattern = './labels/*_linyi/*.csv'
        label_file_path_list = glob.glob(label_file_pattern, recursive=True)

    if not label_file_path_list:
        raise FileNotFoundError(f'No label file found for {intersection}')

    for label_file_path in label_file_path_list:
        with open(label_file_path, 'rb') as f:
            raw_data = f.read(20000)
            result = chardet.detect(raw_data)
        
        label_df = pd.read_csv(label_file_path, encoding=result['encoding'])[['帧号', 'ID', '类型']].dropna(ignore_index=True)
        
        data_path = f'./data/preprocessed_data/{osp.basename(osp.normpath(label_file_path))[:-4]}-data_dict.pkl'
        preprocessed_data_dict = pickle.load(open(data_path, 'rb'))
        frame_number_list = list(preprocessed_data_dict.keys())

        ''' Merge all detections in a single batch '''
        det_df_list = list()
        for frame_number in frame_number_list:
            single_frame_det_df = preprocessed_data_dict[frame_number]['det']
            single_frame_det_df['frame_number'] = frame_number

            det_df_list.append(single_frame_det_df)

        det_df = pd.concat(det_df_list, ignore_index=True)

        ''' Merge all tracks in a single batch '''
        trk_df_list = list()
        for frame_number in frame_number_list:
            single_frame_trk_df = preprocessed_data_dict[frame_number]['trk']
            single_frame_trk_df['frame_number'] = frame_number

            trk_df_list.append(single_frame_trk_df)

        trk_df = pd.concat(trk_df_list, ignore_index=True)
        trk_df_dict = {int(trk_id): trk_df for trk_id, trk_df in trk_df.groupby('trackId')}

        label_ids = set(pd.to_numeric(label_df['ID'], errors='coerce').dropna().astype(int))
        trk_ids = set(trk_df_dict.keys())

        common_ids = sorted(label_ids & trk_ids)
        label_only_ids = sorted(label_ids - trk_ids)
        trk_only_ids = sorted(trk_ids - label_ids)

        print('\n' + '=' * 120 + '\n')
        print(f'Label file: {label_file_path}')

        print(f'存在于label_df和trk_df_dict的trackId: \n{common_ids}\n')
        print(f'存在于label_df但不存在于trk_df_dict的trackId: \n{label_only_ids}\n')
        print(f'存在于trk_df_dict但不存在于label_df的trackId: \n{trk_only_ids}\n')

        pair_data_dict = dict()

        for trk_id, trk in tqdm(trk_df_dict.items()):
            if trk_id not in label_df['ID'].values:
                # print(f'Track ID {trk_id} not found in label data, skipped')
                continue

            trk_category = int(label_df[label_df['ID'] == trk_id]['类型'].values[0])

            single_trk_dict = dict()
            corr_det_df = det_df[det_df['det2ExtTrkId'] == trk_id]

            for row_idx in range(trk.shape[0]):
                single_frame_trk = trk.iloc[row_idx]

                frame_number = int(single_frame_trk['frame_number'])
                single_frame_det = corr_det_df[corr_det_df['frame_number'] == frame_number]

                single_trk_dict[frame_number] = {'trk': single_frame_trk, 'det': single_frame_det}

            pair_data_dict[trk_id] = {'trk': single_trk_dict, 'category': trk_category}

            # print(f'Track ID {trk_id} category: {trk_category}')

        with open(f'./data/pair_data/{osp.basename(osp.normpath(label_file_path))[:-4]}-pair_data_dict.pkl', 'wb') as f:
            pickle.dump(pair_data_dict, f)
