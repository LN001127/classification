import glob
import pickle
import scienceplots

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from collections import defaultdict

# plt.style.use('science')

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


if __name__ == '__main__':

    data_path_pattern = './data/pair_data/172.21.213.76_MSF_TRK_*_export-pair_data_dict.pkl'
    pair_data_dict_list = sorted(glob.glob(data_path_pattern))

    trk_cate_dict = defaultdict(list)

    for pair_data_dict_path in pair_data_dict_list:
        pair_data_dict = pickle.load(open(pair_data_dict_path, 'rb'))

        for trk_id in pair_data_dict.keys():
            trk_dict = pair_data_dict[trk_id]['trk']
            trk_cate = pair_data_dict[trk_id]['category']

            trk_cate_dict[trk_cate].append(trk_dict)

    trk_list = list()
    det_list = list()

    for category in trk_cate_dict.keys():
        single_cate_trk_list = trk_cate_dict[category]

        trk_df_list = list()
        det_df_list = list()

        for trk_dict in single_cate_trk_list:

            for frame_number in trk_dict.keys():
                single_frame_trk_df = trk_dict[frame_number]['trk'].to_frame().T.reset_index(drop=True)[TRK_FEATURE_LIST]
                single_frame_det_df = trk_dict[frame_number]['det'][DET_FEATURE_LIST]

                trk_df_list.append(single_frame_trk_df)
                det_df_list.append(single_frame_det_df)

        trk_df = pd.concat(trk_df_list, ignore_index=True)
        det_df = pd.concat(det_df_list, ignore_index=True)

        trk_df['category'] = category
        det_df['category'] = category

        trk_list.append(trk_df)
        det_list.append(det_df)

    trk_all_df = pd.concat(trk_list, ignore_index=True)
    det_all_df = pd.concat(det_list, ignore_index=True)

    exist_category_list = trk_all_df['category'].unique().tolist()
    exist_category_list.sort()

    CATEGORY_MAPPING = {1: 'Small Car', 2: 'Medium Car', 3: 'Large Car', 4: 'Motorcycle', 5: 'Bicycle', 6: 'Wide and Large Target', 7: 'Pedestrian', 8: 'Unknown', 9: 'Electric Vehicle'}

    num_features = len(TRK_FEATURE_LIST)


    plt.figure(figsize=(16, 8 * num_features))

    for idx, feature in enumerate(TRK_FEATURE_LIST):

        plt.subplot(num_features, 2, idx * 2 + 1)
        sns.boxplot(x='category', y=feature, data=trk_all_df, showmeans=True)
        plt.xlabel('')
        plt.ylabel(feature)
        plt.xticks(
            range(len(exist_category_list)),
            [CATEGORY_MAPPING.get(cate, str(cate)) for cate in exist_category_list]
        )

        plt.subplot(num_features, 2, idx * 2 + 2)
        sns.violinplot(x='category', y=feature, data=trk_all_df)
        plt.xlabel('')
        plt.ylabel(feature)
        plt.xticks(
            range(len(exist_category_list)),
            [CATEGORY_MAPPING.get(cate, str(cate)) for cate in exist_category_list]
        )

    plt.tight_layout()
    plt.savefig('./results/pdfs/Track_feature_distribution.pdf', format='pdf', dpi=600, bbox_inches='tight', pad_inches=0.1)
    # plt.show()


    CATEGORY_MAPPING = {1: 'Small Car', 2: 'Medium Car', 3: 'Large Car', 4: 'Motorcycle', 5: 'Bicycle', 6: 'Wide and Large Target', 7: 'Pedestrian', 8: 'Unknown', 9: 'Electric Vehicle'}

    num_features = len(DET_FEATURE_LIST)


    plt.figure(figsize=(16, 8 * num_features))

    for idx, feature in enumerate(DET_FEATURE_LIST):

        plt.subplot(num_features, 2, idx * 2 + 1)
        sns.boxplot(x='category', y=feature, data=det_all_df, showmeans=True)
        plt.xlabel('')
        plt.ylabel(feature)
        plt.xticks(
            range(len(exist_category_list)),
            [CATEGORY_MAPPING.get(cate, str(cate)) for cate in exist_category_list]
        )

        plt.subplot(num_features, 2, idx * 2 + 2)
        sns.violinplot(x='category', y=feature, data=det_all_df)
        plt.xlabel('')
        plt.ylabel(feature)
        plt.xticks(
            range(len(exist_category_list)),
            [CATEGORY_MAPPING.get(cate, str(cate)) for cate in exist_category_list]
        )

    plt.tight_layout()
    plt.savefig('./results/pdfs/Detection_feature_distribution.pdf', format='pdf', dpi=600, bbox_inches='tight', pad_inches=0.1)
    # plt.show()
