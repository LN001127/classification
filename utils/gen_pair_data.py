import pickle
import pandas as pd

from tqdm import tqdm


if __name__ == '__main__':
    data_sheet_dict = {'093523': 'Sheet1', '094125': 'Sheet2', '094821': 'Sheet3'}
    data_sheet_key_list = list(data_sheet_dict.keys())

    data_idx = 1

    # label_xlsx_path = './labels/172.21.213.76_labels/172.21.213.76车辆类型统计.xlsx'
    label_xlsx_path = './labels/192.168.1.33_labels/20251021（172.21.213.76）亦庄车辆类型统计.xlsx'
    label_df = pd.read_excel(
        label_xlsx_path, 
        sheet_name=data_sheet_dict[data_sheet_key_list[data_idx]]
    )[['帧号', 'ID', '类型']].dropna(ignore_index=True)

    # data_path = f'./data/preprocessed_data/172.21.213.76_MSF_TRK_20251016_{data_sheet_key_list[data_idx]}_export-data_dict.pkl'
    data_path = f'./data/preprocessed_data/172.21.213.76_MSF_TRK_20251020_{data_sheet_key_list[data_idx]}_export-data_dict.pkl'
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

    with open(f'./data/pair_data/172.21.213.76_MSF_TRK_20251020_{data_sheet_key_list[data_idx]}_export-pair_data_dict.pkl', 'wb') as f:
        pickle.dump(pair_data_dict, f)
