import re
import numpy as np

def parse_log_file(log_path):
    """
    从日志文件中解析出混淆矩阵和类别名称。
    """
    with open(log_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    cm_start_index = -1
    report_start_index = -1
    for i, line in enumerate(lines):
        if '=== Confusion Matrix ===' in line:
            cm_start_index = i + 1
        if '=== Classification Report ===' in line:
            report_start_index = i + 1

    if cm_start_index == -1:
        raise ValueError("日志文件中未找到混淆矩阵！")
    if report_start_index == -1:
        raise ValueError("日志文件中未找到分类报告！")

    # 解析混淆矩阵
    cm_lines = []
    for line in lines[cm_start_index:]:
        # 匹配以'['开头的行
        if line.strip().startswith('['):
            # 移除方括号和多余的空格，然后按空格分割
            cleaned_line = line.strip().replace('[', '').replace(']', '')
            cm_lines.append([int(num) for num in cleaned_line.split()])
        else:
            if cm_lines:  # 如果已经读到了矩阵行，就停止
                break
    
    confusion_matrix = np.array(cm_lines)

    # 解析类别名称
    class_names = []
    # 从分类报告标题行之后开始解析
    for line in lines[report_start_index + 2:]:
        line = line.strip()
        # 当遇到空行或总结行时停止
        if not line or line.startswith('accuracy') or line.startswith('macro avg') or line.startswith('weighted avg'):
            break
        # 分割字符串并提取类别名称（可能包含多个单词）
        parts = re.split(r'\s{2,}', line)
        if parts:
            class_names.append(parts[0].strip())
            
    return confusion_matrix, class_names

def calculate_per_class_metrics(confusion_matrix, class_names):
    """
    根据混淆矩阵计算每个类别的准确率和召回率。
    """
    num_classes = confusion_matrix.shape[0]
    per_class_metrics = {}
    total_samples = confusion_matrix.sum()

    if num_classes != len(class_names):
        print(f"警告：混淆矩阵维度 ({num_classes}) 与类别数量 ({len(class_names)}) 不匹配。")
        return {}

    for i in range(num_classes):
        TP = confusion_matrix[i, i]
        FP = confusion_matrix[:, i].sum() - TP
        FN = confusion_matrix[i, :].sum() - TP
        TN = total_samples - (TP + FP + FN)
        
        # 计算准确率 (Accuracy)
        accuracy = (TP + TN) / total_samples if total_samples > 0 else 0
        
        # 计算召回率 (Recall)
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        
        per_class_metrics[class_names[i]] = {'accuracy': accuracy, 'recall': recall}
        
    return per_class_metrics

if __name__ == '__main__':
    # --- 请将此路径修改为你想要分析的日志文件 ---
    log_file_path = 'results/checkpoints/20251023_210350/run.log'
    
    try:
        print(f"正在分析日志文件: {log_file_path}\n")
        cm, classes = parse_log_file(log_file_path)
        
        print("解析出的类别顺序:")
        for i, name in enumerate(classes):
            print(f"  {i}: {name}")
        
        print("\n解析出的混淆矩阵:")
        print(cm)
        
        class_metrics = calculate_per_class_metrics(cm, classes)
        
        print("\n--- 各类别性能指标 ---")
        if class_metrics:
            # 打印表头
            print(f"  {'Class':<18s}  {'Accuracy':<10s}  {'Recall (已在报告中)':<20s}")
            print(f"  {'-'*18}  {'-'*10}  {'-'*20}")
            for class_name, metrics in class_metrics.items():
                print(f"  - {class_name:<18s}: {metrics['accuracy']:.4f}      {metrics['recall']:.4f}")
        else:
            print("计算失败。")

    except (FileNotFoundError, ValueError) as e:
        print(f"错误: {e}")
