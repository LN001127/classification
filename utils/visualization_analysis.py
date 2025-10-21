import json
import glob
import argparse
import imageio
import random
import warnings
import multiprocessing

import numpy as np
import os.path as osp
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms

from tqdm import tqdm
from matplotlib.patches import Rectangle


from json_loader import load_json_with_cleanup


warnings.filterwarnings('ignore')

plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

random.seed(219)

MAX_TRK_NUMs = 65536
COLOR_DICT = {idx: (random.uniform(0.2, 0.8), 
                    random.uniform(0.2, 0.8), 
                    random.uniform(0.2, 0.8)) for idx in range(MAX_TRK_NUMs)}

LABEL_DICT = {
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


def single_frame_analysis(data: dict, data_idx: int, 
                          internel_trk: bool = False,
                          show_label: bool = True,
                          label_df: pd.DataFrame = None,
                          return_fig: bool = False,
                          save: bool = False, save_path: str = None):

    ''' Detections associated with tracks '''
    asso_det_df = pd.DataFrame(data['arm']['dp']['preprocessDetsInfo'])
    scaling_factor = 10_000

    asso_det_df['range']                /= scaling_factor
    asso_det_df['speed']                /= scaling_factor
    asso_det_df['sinAzim']              /= scaling_factor
    asso_det_df['dopplerSNRdB']         /= scaling_factor
    asso_det_df['sinAzimSNRLin']        /= scaling_factor
    asso_det_df['x']                    /= scaling_factor
    asso_det_df['y']                    /= scaling_factor
    asso_det_df['peakVal']              /= scaling_factor
    asso_det_df['vehicleLength']        /= scaling_factor
    asso_det_df['vehicleLengthHalfMax'] /= scaling_factor

    ''' Internal tracks '''
    internel_trk_df = pd.DataFrame(data['arm']['dp']['trackerState'])

    ''' External tracks '''
    externel_trk_df = pd.DataFrame(data['arm']['dp']['trackerOpFinal'])

    if internel_trk:
        trk_pos_x_array  = internel_trk_df['vec'].values[:, 0]
        trk_pos_y_array  = internel_trk_df['vec'].values[:, 3]

        trk_velo_x_array = internel_trk_df['vec'].values[:, 1]
        trk_velo_y_array = internel_trk_df['vec'].values[:, 4]

        trk_ori_array = np.arctan2(trk_velo_y_array, trk_velo_x_array)
        trk_ori_array = np.nan_to_num(trk_ori_array)

        trk_size_x_array = internel_trk_df['xSize'].values / 64
        trk_size_y_array = internel_trk_df['ySize'].values / 64

        trk_id_array     = internel_trk_df['trackId'].values
        trk_ori_array    = np.zeros(trk_pos_x_array.shape[0], dtype=float)
    else:
        
        trk_pos_x_array  = externel_trk_df['x'].values / 64
        trk_pos_y_array  = externel_trk_df['y'].values / 64

        trk_velo_x_array = externel_trk_df['xd'].values / 64
        trk_velo_y_array = externel_trk_df['yd'].values / 64

        trk_ori_array = np.arctan2(trk_velo_y_array, trk_velo_x_array)
        trk_ori_array = np.nan_to_num(trk_ori_array)

        trk_size_x_array = externel_trk_df['xSize'].values / 64
        trk_size_y_array = externel_trk_df['ySize'].values / 64

        trk_id_array     = externel_trk_df['trackId'].values

    fig = plt.figure(figsize=(10, 10))
    
    ax = plt.gca()
    ax.set_aspect('equal', adjustable='box')

    plt.title(f'Frame {data_idx + 1}')
    plt.grid(True, linestyle='--', alpha=0.5, linewidth=0.5)

    for trk_idx in range(trk_pos_x_array.shape[0]):
        center_x = trk_pos_x_array[trk_idx]
        center_y = trk_pos_y_array[trk_idx]
        ori      = trk_ori_array[trk_idx]
        width    = trk_size_x_array[trk_idx]
        height   = trk_size_y_array[trk_idx]

        rect = Rectangle(
            (center_x - width/2, center_y - height/2), 
            width, 
            height,
            linewidth=1.5,
            edgecolor=COLOR_DICT[trk_id_array[trk_idx]],
            facecolor='none',
            alpha=0.9,
        )

        rotation = mtransforms.Affine2D().rotate_around(center_x, center_y, ori - np.pi / 2)
        rect.set_transform(rotation + ax.transData)

        ax.add_patch(rect)

        if label_df.loc[label_df['ID'] == trk_id_array[trk_idx], '类型'].shape[0] > 0:
            trk_label = int(label_df.loc[label_df['ID'] == trk_id_array[trk_idx], '类型'].values[0])
        else:
            trk_label = None

        # if center_x > -50 and center_x < 50 and center_y > 0 and center_y < 200:
        if center_x > -50 and center_x < 50 and center_y > 0 and center_y < 300:
            plt.text(
                center_x, center_y + (height / 2) * 1.5, 
                LABEL_DICT[trk_label] if show_label and trk_label is not None else str(trk_id_array[trk_idx]),
                fontsize=10 if show_label and trk_label is not None else 7,
                ha='center', va='center',
                color=COLOR_DICT[trk_id_array[trk_idx]]
            )

    for det_idx in range(asso_det_df.shape[0]):
        pos_x = asso_det_df['x'][det_idx]
        pos_y = asso_det_df['y'][det_idx]
        
        asso_internel_trk_id = asso_det_df['det2TrkId'][det_idx]
        asso_externel_trk_id = -1
        
        if asso_internel_trk_id != -1:
            matched_track = internel_trk_df[internel_trk_df['trackId'] == asso_internel_trk_id]
            
            if not matched_track.empty:
                row_index = matched_track.index[0]

                if row_index != 65535:
                    asso_externel_trk_id = internel_trk_df['trackIdReport'].values[row_index]

        # asso_externel_trk_id can be 65535, so verify it exists in trk_id_array before indexing
        plt.scatter(
            pos_x, 
            pos_y, 
            c=COLOR_DICT[asso_externel_trk_id] if asso_externel_trk_id != -1 and asso_externel_trk_id in trk_id_array else 'black', 
            s=12,
            marker='o' if asso_externel_trk_id != -1 and asso_externel_trk_id in trk_id_array else 'x'
        )

    # plt.xlim(-50, 50)
    # plt.ylim(0, 200)

    plt.xlim(-50, 50)
    plt.ylim(0, 300)

    plt.xlabel('X', fontsize=12)
    plt.ylabel('Y', fontsize=12)

    if return_fig:
        return fig

    if save:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
    else:
        plt.show()


def _process_frame_worker(args):
    data_idx, json_path, internel_trk, show_label, label_df = args
    try:
        data = load_json_with_cleanup(json_path)
    except json.JSONDecodeError:
        print(f'Warning: Could not decode JSON from {json_path}. Skipping.')
        return None

    try:
        fig = single_frame_analysis(data, data_idx, internel_trk, show_label, label_df, return_fig=True)

        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_argb(), dtype='uint8')
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        image = image[:, :, [1, 2, 3, 0]]

        plt.close(fig)
        
        return image

    except (TypeError, KeyError, IndexError) as e:
        print(f'Warning: Skipping file {json_path} due to unexpected data structure or missing key: {e}')
        
        return None


def multi_frame_analysis(json_dir: str, internel_trk: bool = False, show_label: bool = True, label_df: pd.DataFrame = None, save_path: str = None):
    json_path_list = sorted(glob.glob(osp.join(json_dir, '*.json')))
    
    tasks = [(idx, path, internel_trk, show_label, label_df) for idx, path in enumerate(json_path_list)]
    
    with multiprocessing.Pool() as pool:
        results = list(tqdm(pool.imap(_process_frame_worker, tasks), total=len(tasks)))

    images = [img for img in results if img is not None]
    
    if images:
        imageio.mimsave(save_path, images, fps=10)
    else:
        print('No valid frames processed. GIF not created.')

        

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Visualize radar detections and tracking results')

    # parser.add_argument('--json-dir', type=str, default='./raw_data/172.21.213.76_MSF_TRK_20251020_100343_export', help='Directory containing JSON data files')
    parser.add_argument('--json-dir', type=str, default='./raw_data/172.21.213.76_MSF_TRK_20251020_094821_export', help='Directory containing JSON data files')
    # parser.add_argument('--json-dir', type=str, default='./raw_data/20251020_112400_TRV8-2-D2D3251100008_MSF_TRK_IPis192.168.1.33_192.168.1.33@3077_export', help='Directory containing JSON data files')

    parser.add_argument('--internel-trk', action='store_true', default=False, help='Use internal tracking data for rendering')
    parser.add_argument('--single-frame', action='store_true', default=False, help='Run single-frame analysis')
    parser.add_argument('--data-idx', type=int, default=219, help='Frame index to render')
    parser.add_argument('--save-img', action='store_true', default=False, help='Save single-frame result to file')
    parser.add_argument('--img-save-path', type=str, default='./results/images', help='Directory to save single-frame images')
    parser.add_argument('--gif-save-path', type=str, default='./results/gifs', help='Directory to save multi-frame GIFs')

    parser.add_argument('--show-label', type=bool, default=True, help='Show track label on the figure')

    # parser.add_argument('--label-file-path', type=str, default='./labels/172.21.213.76_labels/172.21.213.76车辆类型统计.xlsx', help='Label file path')
    # parser.add_argument('--label-sheet-name', type=str, default='Sheet3', help='Label sheet name')

    parser.add_argument('--label-file-path', type=str, default='./labels/192.168.1.33_labels/20251021（172.21.213.76）亦庄车辆类型统计.xlsx', help='Label file path')
    parser.add_argument('--label-sheet-name', type=str, default='Sheet3', help='Label sheet name')

    args = parser.parse_args()

    label_df = pd.read_excel(args.label_file_path, sheet_name=args.label_sheet_name)[['帧号', 'ID', '类型']].dropna(ignore_index=True)
    if args.internel_trk:
        args.show_label = False

    if args.single_frame:
        json_path_list = glob.glob(osp.join(args.json_dir, '*.json'))
        json_path = json_path_list[args.data_idx]

        try:
            data = load_json_with_cleanup(json_path)

            single_frame_analysis(
                data=data,
                data_idx=args.data_idx,
                internel_trk=args.internel_trk,
                show_label=args.show_label,
                label_df=label_df,
                return_fig=False,
                save=args.save_img,
                save_path=osp.join(args.img_save_path, args.json_dir.split('/')[-1], f'frame_{args.data_idx+1}.png')
            )

        except json.JSONDecodeError:
            print(f'Warning: Could not decode JSON from {json_path}. Skipping.')
    else:
        multi_frame_analysis(
            json_dir=args.json_dir,
            internel_trk=args.internel_trk,
            show_label=args.show_label,
            label_df=label_df,
            save_path=osp.join(args.gif_save_path, args.json_dir.split('/')[-1] + '.gif')
        )
