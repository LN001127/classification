"""
静态雷达数据转换为车载雷达数据模块

将静态交通雷达获取的trk和det数据转换为运动的车载雷达数据。
主要转换包括：
1. 坐标变换：从全局坐标系转换到车辆坐标系
2. 速度补偿：考虑车辆运动对相对速度的影响
3. 多普勒频移补偿：修正由于车辆运动引起的多普勒频移
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass, field
import os

@dataclass
class VehicleMotion:
    
    x: float 
    y: float  
    heading: float  
    vx: float  
    vy: float 
    ax: float = 0.0  
    ay: float = 0.0 


class StaticToMobileRadarConverter:
    """
    静态雷达数据到车载雷达数据转换器
    """
    
    def __init__(self, 
                 vehicle_trajectory: List[VehicleMotion],
                 frame_times: Optional[List[float]] = None,
                 radar_position_offset: Tuple[float, float] = (0.0, 0.0)):
        """
        初始化转换器
        
        Args:
            vehicle_trajectory: 车辆运动轨迹列表，每个元素对应一帧的车辆状态
            frame_times: 每帧的时间戳（秒）
            radar_position_offset: 雷达在车辆坐标系中的位置偏移 
        """
        self.vehicle_trajectory = vehicle_trajectory
        self.frame_times = frame_times
        self.radar_position_offset = radar_position_offset
        
        if frame_times is None:
            # 等间隔0.1s
            self.frame_times = [i * 0.1 for i in range(len(vehicle_trajectory))]
    
    def transform_track_to_vehicle_frame(self, 
                                        trk_data: pd.Series, 
                                        frame_idx: int) -> pd.Series:
        """
        将跟踪数据从全局坐标系转换到车辆坐标系
        
        Args:
            trk_data: 单帧的跟踪数据
            
        Returns:
            转换后的跟踪数据
        """
        if frame_idx >= len(self.vehicle_trajectory):
            raise ValueError(f"Frame index {frame_idx} exceeds trajectory length")
        
        vehicle = self.vehicle_trajectory[frame_idx]
        trk_global_x = trk_data['x']
        trk_global_y = trk_data['y']
        trk_global_vx = trk_data.get('xd', 0.0)
        trk_global_vy = trk_data.get('yd', 0.0)
        trk_global_ax = trk_data.get('xa', 0.0)
        trk_global_ay = trk_data.get('ya', 0.0)
        
        # 计算目标相对于车辆的位置
        rel_x = trk_global_x - vehicle.x
        rel_y = trk_global_y - vehicle.y
        
        # 考虑雷达在车辆上的位置偏移
        rel_x -= self.radar_position_offset[0]
        rel_y -= self.radar_position_offset[1]
        
        # 旋转到车辆坐标系（车辆航向角为heading）
        cos_h = np.cos(vehicle.heading)
        sin_h = np.sin(vehicle.heading)
        
        # 车辆坐标系
        trk_vehicle_x = -rel_x * sin_h + rel_y * cos_h  
        trk_vehicle_y = rel_x * cos_h + rel_y * sin_h  
        
        # 目标在全局坐标系中的速度
        trk_global_v = np.array([trk_global_vx, trk_global_vy])
        # 车辆在全局坐标系中的速度
        vehicle_global_v = np.array([vehicle.vx, vehicle.vy])
        # 相对速度
        rel_velocity_global = trk_global_v - vehicle_global_v
        
        # 旋转到车辆坐标系：y轴为前方，x轴为右侧
        trk_vehicle_vx = -rel_velocity_global[0] * sin_h + rel_velocity_global[1] * cos_h  
        trk_vehicle_vy = rel_velocity_global[0] * cos_h + rel_velocity_global[1] * sin_h   
        
        # 3. 加速度变换
        vehicle_global_a = np.array([vehicle.ax, vehicle.ay])
        rel_acceleration_global = np.array([trk_global_ax, trk_global_ay]) - vehicle_global_a
        
        trk_vehicle_ax = -rel_acceleration_global[0] * sin_h + rel_acceleration_global[1] * cos_h 
        trk_vehicle_ay = rel_acceleration_global[0] * cos_h + rel_acceleration_global[1] * sin_h   
        
        
        # 创建转换后的数据
        trk_vehicle = trk_data.copy()
        trk_vehicle['x'] = trk_vehicle_x
        trk_vehicle['y'] = trk_vehicle_y
        trk_vehicle['xd'] = trk_vehicle_vx
        trk_vehicle['yd'] = trk_vehicle_vy
        trk_vehicle['xa'] = trk_vehicle_ax
        trk_vehicle['ya'] = trk_vehicle_ay
        
       
        return trk_vehicle
    
    def transform_detection_to_vehicle_frame(self,
                                            det_data: pd.DataFrame,
                                            frame_idx: int) -> pd.DataFrame:
        """
        将检测数据从全局坐标系转换到车辆坐标系
        
        Args:
            det_data: 单帧的检测数据DataFrame
            frame_idx: 帧索引
            
        Returns:
            转换后的检测数据DataFrame
        """
        if frame_idx >= len(self.vehicle_trajectory):
            raise ValueError(f"Frame index {frame_idx} exceeds trajectory length")
        
        vehicle = self.vehicle_trajectory[frame_idx]
        det_vehicle = det_data.copy()
        
        if len(det_vehicle) == 0:
            return det_vehicle
        
        # 获取全局坐标
        det_global_x = det_vehicle['x'].values
        det_global_y = det_vehicle['y'].values
        
        # 计算相对位置
        rel_x = det_global_x - vehicle.x - self.radar_position_offset[0]
        rel_y = det_global_y - vehicle.y - self.radar_position_offset[1]
        
        # 旋转到车辆坐标系
        cos_h = np.cos(vehicle.heading)
        sin_h = np.sin(vehicle.heading)
        
        det_vehicle_x = -rel_x * sin_h + rel_y * cos_h  
        det_vehicle_y = rel_x * cos_h + rel_y * sin_h  
        
        # 更新位置
        det_vehicle['x'] = det_vehicle_x
        det_vehicle['y'] = det_vehicle_y
        
        # 更新距离和角度
        det_vehicle['range'] = np.sqrt(det_vehicle_x**2 + det_vehicle_y**2)
        det_vehicle['azimuth'] = np.arctan2(det_vehicle_x, det_vehicle_y)  # atan2(x, y)：从前方(y轴)到右侧(x轴)的角度
        det_vehicle['sinAzim'] = np.sin(det_vehicle['azimuth'])
        
        # 速度补偿：检测数据中的speed通常是径向速度（多普勒速度）
        det_vehicle['speed'] = self._compensate_doppler_velocity(
            det_vehicle['speed'].values,
            det_vehicle_x,
            det_vehicle_y,
            vehicle
        )
        
        return det_vehicle
    
    def _compensate_doppler_velocity(self,
                                    measured_speed: np.ndarray,
                                    det_x: np.ndarray,
                                    det_y: np.ndarray,
                                    vehicle: VehicleMotion) -> np.ndarray:
        """
        补偿多普勒速度：修正由于车辆运动引起的多普勒频移
        
        在静态雷达中，多普勒速度 = 目标径向速度
        在车载雷达中，多普勒速度 = 目标径向速度 - 车辆径向速度
        
        Args:
            measured_speed: 测量到的多普勒速度（静态雷达）
            det_x: 检测点在车辆坐标系中的x坐标
            det_y: 检测点在车辆坐标系中的y坐标
            vehicle: 车辆运动状态
            
        Returns:
            补偿后的多普勒速度（车载雷达）
        """
        # 计算车辆在车辆坐标系中的速度
        # 车辆在全局坐标系中的速度
        vehicle_global_v = np.array([vehicle.vx, vehicle.vy])
        cos_h = np.cos(vehicle.heading)
        sin_h = np.sin(vehicle.heading)
        
        # 转换到车辆坐标系的速度
        vehicle_vx_vehicle = -vehicle_global_v[0] * sin_h + vehicle_global_v[1] * cos_h  # 右侧（x轴）
        vehicle_vy_vehicle = vehicle_global_v[0] * cos_h + vehicle_global_v[1] * sin_h   # 前方（y轴）
        
        # 计算每个检测点的径向方向
        ranges = np.sqrt(det_x**2 + det_y**2)
        radial_directions_x = det_x / ranges  
        radial_directions_y = det_y / ranges  
        
        # 车辆在径向方向上的速度分量
        vehicle_radial_velocity = (vehicle_vx_vehicle * radial_directions_x + 
                                  vehicle_vy_vehicle * radial_directions_y)
        
        # 补偿：车载雷达的多普勒速度 = 静态雷达的多普勒速度 - 车辆径向速度
        compensated_speed = measured_speed - vehicle_radial_velocity
        
        return compensated_speed
    
    def convert_pair_data_dict(self, 
                              pair_data_dict: Dict,
                              start_frame: int = 0) -> Dict:
        """
        转换整个配对数据字典
        
        Args:
            pair_data_dict: 原始配对数据字典 {trk_id: {'trk': {frame: data}, 'category': cat}}
            start_frame: 起始帧索引（用于对齐车辆轨迹）
            
        Returns:
            转换后的配对数据字典
        """
        converted_dict = {}
        
        for trk_id, trk_info in pair_data_dict.items():
            converted_trk_data = {}
            trk_frames = sorted(trk_info['trk'].keys())
            
            # 这里使用“局部帧索引”而不是原始 frame_number：
            # - 原始 frame_number 可能很大（例如几千），而 vehicle_trajectory 长度有限
            # - 我们只关心轨迹内部的时序关系，不需要保持绝对帧号与轨迹一一对应
            # 因此对每个目标，从 0 开始按顺序为其帧分配索引 0,1,2,...，
            # 这样可以保证不会因为索引超出 vehicle_trajectory 长度而丢掉大量帧，避免 window 数为 0 的问题
            for local_idx, frame_num in enumerate(trk_frames):
                frame_idx = local_idx
                
                if frame_idx >= len(self.vehicle_trajectory):
                    break
                
                frame_data = trk_info['trk'][frame_num]
                
                # 转换跟踪数据（使用局部帧索引）
                converted_trk = self.transform_track_to_vehicle_frame(
                    frame_data['trk'], 
                    frame_idx
                )
                
                # 转换检测数据（使用同一局部帧索引）
                converted_det = self.transform_detection_to_vehicle_frame(
                    frame_data['det'],
                    frame_idx
                )
                
                # 仍然使用原始 frame_number 作为字典键，保证后续窗口滑动逻辑不变
                converted_trk_data[frame_num] = {
                    'trk': converted_trk,
                    'det': converted_det
                }
            
            converted_dict[trk_id] = {
                'trk': converted_trk_data,
                'category': trk_info['category']
            }
        
        return converted_dict


def generate_vehicle_trajectory(motion_type: str = 'straight',
                               duration: float = 100.0,
                               frame_rate: float = 10.0,
                               initial_x: float = 0.0,
                               initial_y: float = 0.0,
                               initial_heading: float = 0.0,
                               speed: float = 15.0,
                               **kwargs) -> List[VehicleMotion]:
    """
    生成车辆运动轨迹
    
    Args:
        motion_type: 运动类型 ('straight', 'turning', 'accelerating', 'custom')
        duration: 运动持续时间（秒）
        frame_rate: 帧率（Hz）
        initial_x: 初始x位置
        initial_y: 初始y位置
        initial_heading: 初始航向角（弧度）
        speed: 速度（m/s）
        **kwargs: 其他运动参数
        
    Returns:
        车辆运动轨迹列表
    """
    num_frames = int(duration * frame_rate)
    dt = 1.0 / frame_rate
    
    trajectory = []
    
    if motion_type == 'straight':
        # 直线运动
        vx = speed * np.cos(initial_heading)
        vy = speed * np.sin(initial_heading)
        
        for i in range(num_frames):
            t = i * dt
            x = initial_x + vx * t
            y = initial_y + vy * t
            trajectory.append(VehicleMotion(x=x, y=y, heading=initial_heading, vx=vx, vy=vy))
    
    elif motion_type == 'turning':
        # 转弯运动
        turn_rate = kwargs.get('turn_rate', 0.1)  # 转弯角速度（rad/s）
        vx = speed * np.cos(initial_heading)
        vy = speed * np.sin(initial_heading)
        
        for i in range(num_frames):
            t = i * dt
            heading = initial_heading + turn_rate * t
            vx = speed * np.cos(heading)
            vy = speed * np.sin(heading)
            
            # 计算位置（考虑转弯半径）
            if abs(turn_rate) > 1e-6:
                radius = speed / abs(turn_rate)
                x = initial_x + radius * (np.sin(heading) - np.sin(initial_heading))
                y = initial_y - radius * (np.cos(heading) - np.cos(initial_heading))
            else:
                x = initial_x + vx * t
                y = initial_y + vy * t
            
            trajectory.append(VehicleMotion(x=x, y=y, heading=heading, vx=vx, vy=vy))
    
    elif motion_type == 'accelerating':
        # 加速运动
        acceleration = kwargs.get('acceleration', 1.0)  # m/s^2
        vx = speed * np.cos(initial_heading)
        vy = speed * np.sin(initial_heading)
        
        for i in range(num_frames):
            t = i * dt
            current_speed = speed + acceleration * t
            vx = current_speed * np.cos(initial_heading)
            vy = current_speed * np.sin(initial_heading)
            x = initial_x + speed * t * np.cos(initial_heading) + 0.5 * acceleration * t**2 * np.cos(initial_heading)
            y = initial_y + speed * t * np.sin(initial_heading) + 0.5 * acceleration * t**2 * np.sin(initial_heading)
            
            trajectory.append(VehicleMotion(x=x, y=y, heading=initial_heading, vx=vx, vy=vy, ax=acceleration*np.cos(initial_heading), ay=acceleration*np.sin(initial_heading)))
    
    else:
        raise ValueError(f"Unknown motion type: {motion_type}")
    
    return trajectory


if __name__ == '__main__':
    # 示例用法
    import pickle
    import glob
    
    # 1. 生成车辆轨迹
    vehicle_trajectory = generate_vehicle_trajectory(
        motion_type='straight',
        duration=100.0,
        frame_rate=10.0,
        initial_x=0.0,
        initial_y=0.0,
        initial_heading=np.pi / 2, 
        speed=15.0 
    )
    
    # 2. 创建转换器
    converter = StaticToMobileRadarConverter(
        vehicle_trajectory=vehicle_trajectory,
        radar_position_offset=(0.0, 0.0)  
    )
    
    # 3. 加载原始数据
    pair_data_pattern = './data/pair_data/*_MSF_TRK_*_export-pair_data_dict.pkl'
    pair_data_path_list = glob.glob(pair_data_pattern)
    
    for pair_data_path in pair_data_path_list:
        print(f"Processing {pair_data_path}")
        pair_data_dict = pickle.load(open(pair_data_path, 'rb'))
        
        # 4. 转换数据
        converted_dict = converter.convert_pair_data_dict(pair_data_dict, start_frame=0)
        
        output_path = pair_data_path.replace('pair_data', 'pair_data_mobile')
        output_path = output_path.replace('.pkl', '_mobile.pkl')

        # ★★★ 自动创建目录 ★★★
        output_dir = os.path.dirname(output_path)
        os.makedirs(output_dir, exist_ok=True)

        with open(output_path, 'wb') as f:
            pickle.dump(converted_dict, f)

        
        print(f"Saved converted data to {output_path}")

