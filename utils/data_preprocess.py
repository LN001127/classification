import glob
import json
import pickle
import os.path as osp
import pandas as pd


from tqdm import tqdm
from json_loader import load_json_with_cleanup


def single_frame_preprocess(data: dict):
    frame_number = data['frameNumber']

    ''' Detections associated with tracks '''
    asso_det_df = pd.DataFrame(data['arm']['dp']['preprocessDetsInfo'])
    det_scaling_factor = 10_000

    asso_det_df['range']                /= det_scaling_factor
    asso_det_df['speed']                /= det_scaling_factor
    asso_det_df['sinAzim']              /= det_scaling_factor
    asso_det_df['dopplerSNRdB']         /= det_scaling_factor
    asso_det_df['sinAzimSNRLin']        /= det_scaling_factor
    asso_det_df['x']                    /= det_scaling_factor
    asso_det_df['y']                    /= det_scaling_factor
    asso_det_df['peakVal']              /= det_scaling_factor
    asso_det_df['vehicleLength']        /= det_scaling_factor
    asso_det_df['vehicleLengthHalfMax'] /= det_scaling_factor

    asso_det_df['det2ExtTrkId'] = -1

    ''' Internal tracks '''
    internel_trk_df = pd.DataFrame(data['arm']['dp']['trackerState'])

    ''' External tracks '''
    externel_trk_df = pd.DataFrame(data['arm']['dp']['trackerOpFinal'])
    trk_scaling_factor = 64

    externel_trk_df['x']       /= trk_scaling_factor
    externel_trk_df['y']       /= trk_scaling_factor
    externel_trk_df['xd']      /= trk_scaling_factor
    externel_trk_df['yd']      /= trk_scaling_factor
    externel_trk_df['xa']      /= trk_scaling_factor
    externel_trk_df['ya']      /= trk_scaling_factor
    externel_trk_df['xSize']   /= trk_scaling_factor
    externel_trk_df['ySize']   /= trk_scaling_factor
    externel_trk_df['trackId']  = externel_trk_df['trackId'].astype(int)

    for det_idx in range(asso_det_df.shape[0]):
        asso_internel_trk_id = asso_det_df.loc[det_idx, 'det2TrkId']

        if asso_internel_trk_id != -1:
            matched_track = internel_trk_df[internel_trk_df['trackId'] == asso_internel_trk_id]

            if not matched_track.empty:
                row_index = matched_track.index[0]

                if row_index != 65535:
                    track_id_report = internel_trk_df.loc[row_index, 'trackIdReport']
                    asso_det_df.at[det_idx, 'det2ExtTrkId'] = track_id_report

    return frame_number, {'det': asso_det_df, 'trk': externel_trk_df}


if __name__ == '__main__':

    raw_data_pattern = './raw_data/172.21.213.76_MSF_TRK_*_export'
    raw_data_path_list = glob.glob(raw_data_pattern)

    for raw_data_path in raw_data_path_list:
        json_path_list = glob.glob(osp.join(raw_data_path, '*.json'))
        data_dict = dict()

        for json_path in tqdm(json_path_list):
            try:
                data = load_json_with_cleanup(json_path)
            except json.JSONDecodeError:
                print(f'Warning: Could not decode JSON from {json_path}. Skipping.')
                continue

            try:
                frame_number, frame_data = single_frame_preprocess(data)
                data_dict[frame_number] = frame_data
            except Exception as e:
                print(f'Warning: Could not preprocess data from {json_path}. Skipping.')
                continue

        save_path = osp.join('./data/preprocessed_data', osp.basename(osp.normpath(raw_data_path)) + '-data_dict.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(data_dict, f)
