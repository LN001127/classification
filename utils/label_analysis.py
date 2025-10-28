import pandas as pd
import matplotlib.pyplot as plt
import glob

import chardet
from matplotlib import font_manager as fm
from matplotlib import cm 


plt.rcParams['axes.unicode_minus'] = False

FONT_PATH = r'C:\Windows\Fonts\simsun.ttc'
SONG_BOLD_FONT = fm.FontProperties(fname=FONT_PATH, weight='bold', size=12)


if __name__ == '__main__':

    intersection = 'yizhuang'  # 'linyi'

    if intersection == 'yizhuang':
        label_file_pattern = './labels/*_yizhuang/*.csv'
        label_file_path_list = glob.glob(label_file_pattern, recursive=True)

    elif intersection == 'linyi':
        label_file_pattern = './labels/*_linyi/*.csv'
        label_file_path_list = glob.glob(label_file_pattern, recursive=True)

    if not label_file_path_list:
        raise FileNotFoundError(f'No label file found for Yi Zhuang')

    label_df_list = list()
    for label_file_path in label_file_path_list:
        with open(label_file_path, 'rb') as f:
            raw_data = f.read(20000)
            result = chardet.detect(raw_data)

        label_df = pd.read_csv(label_file_path, encoding=result['encoding'])[['帧号', 'ID', '类型']].dropna(ignore_index=True)
        label_df_list.append(label_df)

    type_dict = {1: 'Small car', 2: 'Medium car', 3: 'Large car', 4: 'Motorcycle', 5: 'Bicycle', 6: 'Wide and Large Target', 7: 'Pedestrian', 8: 'Unknown Target', 9: 'Electric Vehicle'}
    
    type_counts_list = list()
    for label_df in label_df_list:
        type_counts = label_df['类型'].value_counts()
        type_counts_list.append(type_counts)
    
    type_counts_all = pd.concat(label_df_list)['类型'].value_counts()

    colors = cm.get_cmap('Paired', len(type_dict)).colors 
    palette = {
        idx: colors[i]
        for i, idx in enumerate(sorted(type_dict.keys()))
    }

    counts_list = [(label_file_path_list[idx].split('_')[-3] + '_' + label_file_path_list[idx].split('_')[-2], type_counts_list[idx]) for idx in range(len(label_file_path_list))]
    counts_list.append(('All Sheets', type_counts_all))
    
    idx = 0
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    for ax, (sheet_name, counts) in zip(axes.flatten(), counts_list):
        ordered_counts = counts.sort_index()
        pie_colors = [palette[type_id] for type_id in ordered_counts.index]
        
        wedges, texts, autotexts = ax.pie(
            ordered_counts, 
            labels=None, 
            autopct='%1.1f%%', 
            startangle=90, 
            counterclock=False, 
            textprops={'fontproperties': SONG_BOLD_FONT}, 
            colors=pie_colors
        )
        
        legend_labels = [ 
            f'{type_dict[type_id]} ({ordered_counts[type_id]})' 
            for type_id in ordered_counts.index 
        ]
        
        ax.legend(
            wedges, 
            legend_labels, 
            loc='upper center', 
            bbox_to_anchor=(0.5, 0), 
            ncol=3, 
            prop=SONG_BOLD_FONT, 
        )
        
        if idx < 6:
            ax.set_title(f'{sheet_name} 类型分布', fontproperties=SONG_BOLD_FONT)
        else:
            ax.set_title('All sheets 类型分布', fontproperties=SONG_BOLD_FONT)

        ax.axis('equal')
        idx += 1
        
    for i in range(idx, len(axes.flatten())):
        axes.flatten()[i].axis('off')

    plt.tight_layout()
    plt.savefig(f'./results/images/category_distribution.png', dpi=600, bbox_inches='tight', pad_inches=0.1)
    plt.show()
    