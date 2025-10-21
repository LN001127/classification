import pandas as pd
import matplotlib.pyplot as plt

from matplotlib import font_manager as fm


plt.rcParams['axes.unicode_minus'] = False

FONT_PATH = r'C:\Windows\Fonts\simsun.ttc'
SONG_BOLD_FONT = fm.FontProperties(fname=FONT_PATH, weight='bold', size=12)


if __name__ == '__main__':
    # sheet_name_dict = {'Sheet1': '20251016_095938', 'Sheet2': '20251016_105903', 'Sheet3': '20251016_110515', 'All Sheets': 'All Sheets'}
    sheet_name_dict = {'Sheet1': '20251020_093523', 'Sheet2': '20251020_094125', 'Sheet3': '20251020_094821', 'All Sheets': 'All Sheets'}
    type_dict = {1: '小车', 2: '中车', 3: '大车', 4: '摩托车', 5: '自行车', 6: '宽大目标', 7: '行人', 8: '未知目标', 9: '电动车'}

    # label_xlsx_path = './labels/172.21.213.76_labels/172.21.213.76车辆类型统计.xlsx'
    label_xlsx_path = './labels/192.168.1.33_labels/20251021（172.21.213.76）亦庄车辆类型统计.xlsx'

    df_sheet_1 = pd.read_excel(label_xlsx_path, sheet_name='Sheet1')[['帧号', 'ID', '类型']].dropna(ignore_index=True)
    df_sheet_2 = pd.read_excel(label_xlsx_path, sheet_name='Sheet2')[['帧号', 'ID', '类型']].dropna(ignore_index=True)
    df_sheet_3 = pd.read_excel(label_xlsx_path, sheet_name='Sheet3')[['帧号', 'ID', '类型']].dropna(ignore_index=True)

    type_counts_sheet_1 = df_sheet_1['类型'].value_counts()
    type_counts_sheet_2 = df_sheet_2['类型'].value_counts()
    type_counts_sheet_3 = df_sheet_3['类型'].value_counts()
    type_counts_all = pd.concat([df_sheet_1, df_sheet_2, df_sheet_3])['类型'].value_counts()

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    counts_list = [
        ('Sheet1', type_counts_sheet_1),
        ('Sheet2', type_counts_sheet_2),
        ('Sheet3', type_counts_sheet_3),
        ('All Sheets', type_counts_all),
    ]

    default_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    palette = {
        idx + 1: default_colors[idx % len(default_colors)]
        for idx in range(len(type_dict))
    }

    for ax, (sheet_name, counts) in zip(axes, counts_list):

        ordered_counts = counts.sort_index()
        wedges, texts, autotexts = ax.pie(
            ordered_counts,
            labels=None,
            autopct='%1.1f%%',
            startangle=90,
            counterclock=False,
            textprops={'fontproperties': SONG_BOLD_FONT},
            colors=[palette[idx] for idx in ordered_counts.index]
        )

        legend_labels = [
            f'{type_dict[idx]} ({ordered_counts[idx]})'
            for idx in ordered_counts.index
        ]

        ax.legend(
            wedges,
            legend_labels,
            loc='upper center',
            bbox_to_anchor=(0.5, 0),
            ncol=3,
            prop=SONG_BOLD_FONT,
        )

        ax.set_title(f'{sheet_name_dict[sheet_name]} 类型分布', fontproperties=SONG_BOLD_FONT)
        ax.axis('equal')

    plt.tight_layout()
    plt.savefig(f'./results/images/category_distribution.png', dpi=600, bbox_inches='tight', pad_inches=0.1)
    plt.show()
    