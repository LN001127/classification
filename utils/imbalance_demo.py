#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
类别不均衡处理示例脚本
演示如何使用不同的方法处理不均衡数据
"""

from gen_classfi_data import *

def quick_demo():
    """快速演示不同方法的效果"""
    print("交通分类类别不均衡处理演示")
    print("="*50)
    
    # 数据路径（根据实际情况修改）
    data_pattern = './data/pair_data/172.21.213.76_MSF_TRK_20251020_*_export-pair_data_dict.pkl'
    
    try:
        # 加载数据
        print("1. 加载数据...")
        train_obj_list, test_obj_list = load_track_data(data_pattern)
        
        # 生成特征
        print("2. 生成特征...")
        train_features, train_labels = generate_windowed_features(train_obj_list, window_size=8)
        test_features, test_labels = generate_windowed_features(test_obj_list, window_size=8)
        
        # 分析类别分布
        print("3. 分析类别分布...")
        analyze_class_distribution(train_labels, "原始训练集分布")
        
        # 只训练推荐方法
        print("4. 训练推荐的组合方法...")
        model, X_train, X_test, y_train, y_test = train_classifier(
            train_features, train_labels, test_features, test_labels,
            use_class_weights=True, use_smote=True, random_state=219
        )
        
        # 评估模型
        print("5. 评估模型...")
        importance_df, performance_df = evaluate_model(model, X_train, X_test, y_train, y_test)
        
        print("演示完成！请查看results文件夹中的可视化结果。")
        
    except Exception as e:
        print(f"演示过程中出现错误: {e}")
        print("请确保数据文件存在并且安装了所有必需的依赖包。")
        print("运行: pip install -r requirements.txt")

def method_comparison_demo():
    """比较不同方法的演示"""
    print("方法比较演示")
    print("="*30)
    
    data_pattern = './data/pair_data/172.21.213.76_MSF_TRK_20251020_*_export-pair_data_dict.pkl'
    
    try:
        results, best_method = main(data_path_pattern=data_pattern, compare_all_methods=True)
        print(f"\n最佳方法: {best_method}")
        print("详细结果已保存到results文件夹")
        
    except Exception as e:
        print(f"比较过程中出现错误: {e}")

if __name__ == '__main__':
    import sys
    
    print("选择演示模式:")
    print("1. 快速演示（只使用推荐方法）")
    print("2. 方法比较演示（比较所有方法）")
    
    choice = input("请输入选择 (1 或 2): ")
    
    if choice == '1':
        quick_demo()
    elif choice == '2':
        method_comparison_demo()
    else:
        print("无效选择，运行快速演示...")
        quick_demo()
