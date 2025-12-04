import json
import glob
import argparse
import imageio
import random
import warnings
import multiprocessing
import chardet
import io

import numpy as np
import os.path as osp
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from PIL import Image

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


def is_track_in_focus_area(center_x, center_y, width, height, orientation, focus_y_min=55, focus_y_max=65):

    half_width = width / 2
    half_height = height / 2
    
    corners_local = [
        (-half_width, -half_height),
        (half_width, -half_height),
        (half_width, half_height),
        (-half_width, half_height)
    ]
    
    rotation_angle = orientation - np.pi / 2
    cos_theta = np.cos(rotation_angle)
    sin_theta = np.sin(rotation_angle)
    
    corners_global = []
    for local_x, local_y in corners_local:
        global_x = center_x + local_x * cos_theta - local_y * sin_theta
        global_y = center_y + local_x * sin_theta + local_y * cos_theta
        corners_global.append((global_x, global_y))
    
    for _, y in corners_global:
        if focus_y_min <= y <= focus_y_max:
            return True
    
    y_coords = [y for _, y in corners_global]
    min_y = min(y_coords)
    max_y = max(y_coords)
    
    return not (max_y < focus_y_min or min_y > focus_y_max)


def single_frame_analysis(data: dict, data_idx: int, 
                          internel_trk: bool = False,
                          show_label: bool = True,
                          label_df: pd.DataFrame = None,
                          return_fig: bool = False,
                          save: bool = False, save_path: str = None,
                          enable_focus_area: bool = True,
                          focus_y_min: float = 55, focus_y_max: float = 65):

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

    track_focus_status = {}
    
    for trk_idx in range(trk_pos_x_array.shape[0]):
        center_x = trk_pos_x_array[trk_idx]
        center_y = trk_pos_y_array[trk_idx]
        ori      = trk_ori_array[trk_idx]
        width    = trk_size_x_array[trk_idx]
        height   = trk_size_y_array[trk_idx]
        
        in_focus_area = is_track_in_focus_area(center_x, center_y, width, height, ori, focus_y_min, focus_y_max) if enable_focus_area else True
        track_focus_status[trk_id_array[trk_idx]] = in_focus_area
        
        alpha_value = 1 if in_focus_area else 0.09

        rect = Rectangle(
            (center_x - width/2, center_y - height/2), 
            width, 
            height,
            linewidth=1.5,
            edgecolor=COLOR_DICT[trk_id_array[trk_idx]],
            facecolor='none',
            alpha=alpha_value,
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
                color=COLOR_DICT[trk_id_array[trk_idx]],
                alpha=alpha_value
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
        det_alpha = 1
        if asso_externel_trk_id != -1 and asso_externel_trk_id in track_focus_status:
            det_alpha = 1 if track_focus_status[asso_externel_trk_id] else 0.09
        # elif asso_externel_trk_id == -1:
        else:
            det_alpha = 0.09
            
        plt.scatter(
            pos_x, 
            pos_y, 
            c=COLOR_DICT[asso_externel_trk_id] if asso_externel_trk_id != -1 and asso_externel_trk_id in trk_id_array else 'black', 
            s=12,
            marker='o' if asso_externel_trk_id != -1 and asso_externel_trk_id in trk_id_array else 'x',
            alpha=det_alpha
        )

    plt.xlim(-50, 50)
    plt.ylim(0, 300)
    
    if enable_focus_area:
        # plt.axhline(y=focus_y_min, color='red', linestyle='--', alpha=0.6, linewidth=1, label='Focus Area')
        # plt.axhline(y=focus_y_max, color='red', linestyle='--', alpha=0.6, linewidth=1)
        plt.axhspan(focus_y_min, focus_y_max, alpha=0.09, color='red', label=f'Focus Region (y: {int(focus_y_min)}m-{int(focus_y_max)}m)')
        plt.legend(loc='upper right')
    
    plt.xlabel('X', fontsize=12)
    plt.ylabel('Y', fontsize=12)

    if return_fig:
        return fig

    if save:
        plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=0.1)
    else:
        plt.show()


def _process_frame_worker(args):
    data_idx, json_path, internel_trk, show_label, label_df, enable_focus_area, focus_y_min, focus_y_max = args
    try:
        data = load_json_with_cleanup(json_path)
    except json.JSONDecodeError:
        print(f'Warning: Could not decode JSON from {json_path}. Skipping.')
        return None

    try:
        fig = single_frame_analysis(data, data_idx, internel_trk, show_label, label_df, return_fig=True,
                                   enable_focus_area=enable_focus_area, focus_y_min=focus_y_min, focus_y_max=focus_y_max)

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', pad_inches=0.01, facecolor='white')
        buf.seek(0)
        
        pil_image = Image.open(buf)
        image = np.array(pil_image)
        
        if image.shape[2] == 3:
            alpha = np.ones((image.shape[0], image.shape[1], 1), dtype=image.dtype) * 255
            image = np.concatenate([image, alpha], axis=2)
        
        buf.close()
        plt.close(fig)
        
        return image

    except (TypeError, KeyError, IndexError) as e:
        print(f'Warning: Skipping file {json_path} due to unexpected data structure or missing key: {e}')
        
        return None


def multi_frame_analysis(json_dir: str, internel_trk: bool = False, show_label: bool = True, label_df: pd.DataFrame = None, 
                         save_path: str = None, enable_focus_area: bool = True, focus_y_min: float = 55, focus_y_max: float = 65):
    json_path_list = sorted(glob.glob(osp.join(json_dir, '*.json')))[:800]
    
    tasks = [(idx, path, internel_trk, show_label, label_df, enable_focus_area, focus_y_min, focus_y_max) 
             for idx, path in enumerate(json_path_list)]
    
    with multiprocessing.Pool() as pool:
        results = list(tqdm(pool.imap(_process_frame_worker, tasks), total=len(tasks)))

    images = [img for img in results if img is not None]
    
    if images:
        max_height = max(img.shape[0] for img in images)
        max_width = max(img.shape[1] for img in images)
        
        normalized_images = []
        for img in images:
            h, w = img.shape[0], img.shape[1]
            
            if h == max_height and w == max_width:
                normalized_images.append(img)
                continue
            
            normalized = np.ones((max_height, max_width, 4), dtype=img.dtype) * 255
            
            y_offset = (max_height - h) // 2
            x_offset = (max_width - w) // 2
            
            normalized[y_offset:y_offset+h, x_offset:x_offset+w] = img
            normalized_images.append(normalized)
        
        imageio.mimsave(save_path, normalized_images, fps=10)
    else:
        print('No valid frames processed. GIF not created.')

        
if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Visualize radar detections and tracking results')

    parser.add_argument('--json-dir', type=str, default='./raw_data/10.3.144.139_MSF_TRK_20251027_143345_export', help='Directory containing JSON data files')

    parser.add_argument('--internel-trk', action='store_true', default=False, help='Use internal tracking data for rendering')
    parser.add_argument('--single-frame', action='store_true', default=False, help='Run single-frame analysis')
    parser.add_argument('--data-idx', type=int, default=219, help='Frame index to render')
    parser.add_argument('--save-img', action='store_true', default=False, help='Save single-frame result to file')
    parser.add_argument('--img-save-path', type=str, default='./results/images', help='Directory to save single-frame images')
    parser.add_argument('--gif-save-path', type=str, default='./results/gifs', help='Directory to save multi-frame GIFs')

    parser.add_argument('--show-label', type=bool, default=True, help='Show track label on the figure')
    parser.add_argument('--enable-focus-area', action='store_true', default=True, help='Enable focus area highlighting')
    parser.add_argument('--focus-y-min', type=float, default=55.0, help='Focus area minimum y coordinate')
    parser.add_argument('--focus-y-max', type=float, default=65.0, help='Focus area maximum y coordinate')

    args = parser.parse_args()

    file_name_stem = osp.basename(osp.normpath(args.json_dir))
    pattern = osp.join('labels', '**', file_name_stem + '.csv')
    label_file_path_list = glob.glob(pattern, recursive=True)
    if not label_file_path_list:
        raise FileNotFoundError(f'No label file found for json_dir: {args.json_dir}')

    label_file_path = label_file_path_list[0]
    with open(label_file_path, 'rb') as f:
        raw_data = f.read(20000)
        result = chardet.detect(raw_data)
    label_df = pd.read_csv(label_file_path, encoding=result['encoding'])[['帧号', 'ID', '类型']].dropna(ignore_index=True)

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
                save_path=osp.join(args.img_save_path, args.json_dir.split('/')[-1], f'frame_{args.data_idx+1}.png'),
                enable_focus_area=args.enable_focus_area,
                focus_y_min=args.focus_y_min,
                focus_y_max=args.focus_y_max
            )

        except json.JSONDecodeError:
            print(f'Warning: Could not decode JSON from {json_path}. Skipping.')
    else:
        multi_frame_analysis(
            json_dir=args.json_dir,
            internel_trk=args.internel_trk,
            show_label=args.show_label,
            label_df=label_df,
            save_path=osp.join(args.gif_save_path, args.json_dir.split('/')[-1] + '.gif'),
            enable_focus_area=args.enable_focus_area,
            focus_y_min=args.focus_y_min,
            focus_y_max=args.focus_y_max
        )
