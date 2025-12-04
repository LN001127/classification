"""
静态雷达数据转换为车载雷达数据的使用示例

本脚本演示如何将静态交通雷达数据转换为车载雷达数据
"""

import pickle
import glob
import numpy as np
from static_to_mobile_radar_converter import (
    StaticToMobileRadarConverter,
    generate_vehicle_trajectory,
    VehicleMotion
)


def example_straight_motion():
    """示例1：车辆直线运动（沿Y轴行驶）"""
    print("=" * 60)
    print("示例1：车辆直线运动（沿Y轴行驶）")
    print("=" * 60)
    print("车辆在Y轴上行驶，Y轴为车辆前方方向")
    print("=" * 60)
    
    # 生成直线运动轨迹（沿y轴正方向，速度15 m/s）
    # 注意：如果车辆在Y轴上行驶，initial_heading应该是π/2（90度，正北方向）
    vehicle_trajectory = generate_vehicle_trajectory(
        motion_type='straight',
        duration=100.0,  # 100秒
        frame_rate=10.0,  # 10 Hz
        initial_x=0.0,    # 车辆初始位置在原点
        initial_y=0.0,    # 车辆初始位置在原点
        initial_heading=np.pi / 2,  # 90度（π/2弧度），正北方向，沿Y轴正方向行驶
        speed=15.0  
    )
    
    print(f"生成了 {len(vehicle_trajectory)} 帧车辆轨迹")
    print(f"车辆初始位置: ({vehicle_trajectory[0].x:.2f}, {vehicle_trajectory[0].y:.2f})")
    print(f"车辆最终位置: ({vehicle_trajectory[-1].x:.2f}, {vehicle_trajectory[-1].y:.2f})")
    print(f"车辆速度: {np.sqrt(vehicle_trajectory[0].vx**2 + vehicle_trajectory[0].vy**2):.2f} m/s")
    
    return vehicle_trajectory


def example_turning_motion():
    """示例2：车辆转弯运动"""
    print("\n" + "=" * 60)
    print("示例2：车辆转弯运动")
    print("=" * 60)
    
    # 生成转弯运动轨迹
    vehicle_trajectory = generate_vehicle_trajectory(
        motion_type='turning',
        duration=50.0,
        frame_rate=10.0,
        initial_x=0.0,
        initial_y=0.0,
        initial_heading=0.0,  # 初始方向：正东
        speed=12.0,  # 12 m/s
        turn_rate=0.1  # 转弯角速度 0.1 rad/s ≈ 5.7度/秒
    )
    
    print(f"生成了 {len(vehicle_trajectory)} 帧车辆轨迹")
    print(f"车辆初始航向: {vehicle_trajectory[0].heading * 180 / np.pi:.2f} 度")
    print(f"车辆最终航向: {vehicle_trajectory[-1].heading * 180 / np.pi:.2f} 度")
    
    return vehicle_trajectory


def example_accelerating_motion():
    """示例3：车辆加速运动"""
    print("\n" + "=" * 60)
    print("示例3：车辆加速运动")
    print("=" * 60)
    
    # 生成加速运动轨迹
    vehicle_trajectory = generate_vehicle_trajectory(
        motion_type='accelerating',
        duration=30.0,
        frame_rate=10.0,
        initial_x=0.0,
        initial_y=0.0,
        initial_heading=np.pi / 2,  
        speed=10.0,  
        acceleration=0.0  
    )
    
    print(f"生成了 {len(vehicle_trajectory)} 帧车辆轨迹")
    print(f"车辆初始速度: {np.sqrt(vehicle_trajectory[0].vx**2 + vehicle_trajectory[0].vy**2):.2f} m/s")
    print(f"车辆最终速度: {np.sqrt(vehicle_trajectory[-1].vx**2 + vehicle_trajectory[-1].vy**2):.2f} m/s")
    
    return vehicle_trajectory


def convert_data_file(pair_data_path: str, 
                     vehicle_trajectory: list,
                     output_path: str = None):
    """
    转换单个数据文件
    
    Args:
        pair_data_path: 输入数据文件路径
        vehicle_trajectory: 车辆运动轨迹
        output_path: 输出文件路径（如果为None则自动生成）
    """
    print(f"\n转换文件: {pair_data_path}")
    
    # 创建转换器
    converter = StaticToMobileRadarConverter(
        vehicle_trajectory=vehicle_trajectory,
        radar_position_offset=(0.0, 0.0)  # 雷达在车辆中心
    )
    
    # 加载原始数据
    with open(pair_data_path, 'rb') as f:
        pair_data_dict = pickle.load(f)
    
    print(f"原始数据包含 {len(pair_data_dict)} 个跟踪目标")
    
    # 转换数据
    converted_dict = converter.convert_pair_data_dict(pair_data_dict, start_frame=0)
    
    print(f"转换后数据包含 {len(converted_dict)} 个跟踪目标")
    
    # 保存转换后的数据
    if output_path is None:
        output_path = pair_data_path.replace('pair_data', 'pair_data_mobile')
        output_path = output_path.replace('.pkl', '_mobile.pkl')
    
    # 确保输出目录存在
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'wb') as f:
        pickle.dump(converted_dict, f)
    
    print(f"已保存转换后的数据到: {output_path}")
    
    return converted_dict


def main():
    """主函数：演示完整转换流程"""
    print("\n" + "=" * 60)
    print("静态雷达数据转换为车载雷达数据")
    print("=" * 60)
    
    # 选择车辆运动模式
    print("\n请选择车辆运动模式：")
    print("1. 直线运动")
    print("2. 转弯运动")
    print("3. 加速运动")
    
    choice = input("请输入选择 (1/2/3，默认1): ").strip() or "1"
    
    if choice == "1":
        vehicle_trajectory = example_straight_motion()
    elif choice == "2":
        vehicle_trajectory = example_turning_motion()
    elif choice == "3":
        vehicle_trajectory = example_accelerating_motion()
    else:
        print("无效选择，使用默认直线运动")
        vehicle_trajectory = example_straight_motion()
    
    # 查找数据文件
    pair_data_pattern = './data/pair_data/*_MSF_TRK_*_export-pair_data_dict.pkl'
    pair_data_path_list = glob.glob(pair_data_pattern)
    
    if not pair_data_path_list:
        print(f"\n未找到数据文件，请检查路径: {pair_data_pattern}")
        return
    
    print(f"\n找到 {len(pair_data_path_list)} 个数据文件")
    
    # 转换所有文件
    for pair_data_path in pair_data_path_list:
        try:
            convert_data_file(pair_data_path, vehicle_trajectory)
        except Exception as e:
            print(f"转换文件 {pair_data_path} 时出错: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("转换完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()



