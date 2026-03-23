import pickle
import numpy as np
import os

TARGET_CLASSES = ['car', 'truck', 'bus', 'bicycle', 'pedestrian']

NUSC_TO_CUSTOM_MAP = {
    'car': 'car',
    'truck': 'truck',
    'construction_vehicle': 'truck', 
    'trailer': 'truck',              
    'bus': 'bus',
    'motorcycle': 'bicycle',         
    'bicycle': 'bicycle',
    'pedestrian': 'pedestrian'
}

def process_custom_infos(custom_infos):
    for info in custom_infos:
        old_path = info['lidar_path']
        # 你的 create_data 里写的是 osp.relpath，所以它本来就是 data/custom/...
        # 如果不是，就强行补上 data/
        if not old_path.startswith('data/'):
            info['lidar_path'] = os.path.join('data', old_path)
    return custom_infos


def align_nusc_to_custom(nusc_infos):
    """将 nuScenes 洗成自定义格式，并应用类别映射"""
    aligned_infos = []
    
    for info in nusc_infos:
        keep_indices = [i for i, name in enumerate(info['gt_names']) if name in NUSC_TO_CUSTOM_MAP]
        if len(keep_indices) == 0: 
            continue
            
        filtered_names = info['gt_names'][keep_indices]
        nusc_boxes = info['gt_boxes'][keep_indices] 
        
        mapped_names = np.array([NUSC_TO_CUSTOM_MAP[name] for name in filtered_names])
        info['gt_names'] = mapped_names
        
        aligned_boxes = np.zeros((len(nusc_boxes), 9), dtype=np.float32)
        
        # RFU -> FLU 
        aligned_boxes[:, 0] = nusc_boxes[:, 1]
        aligned_boxes[:, 1] = -nusc_boxes[:, 0]
        aligned_boxes[:, 2] = nusc_boxes[:, 2]
        
        aligned_boxes[:, 3] = nusc_boxes[:, 4]  
        aligned_boxes[:, 4] = nusc_boxes[:, 3]  
        aligned_boxes[:, 5] = nusc_boxes[:, 5]  
        
        if nusc_boxes.shape[1] >= 9:
            aligned_boxes[:, 6] = nusc_boxes[:, 7]  
            aligned_boxes[:, 7] = -nusc_boxes[:, 6] 
        else:
            aligned_boxes[:, 6] = 0.0
            aligned_boxes[:, 7] = 0.0
            
        aligned_boxes[:, 8] = nusc_boxes[:, 8] - (np.pi / 2.0)
        aligned_boxes[:, 8] = (aligned_boxes[:, 8] + np.pi) % (2 * np.pi) - np.pi
        
        info['gt_boxes'] = aligned_boxes
        info['gt_boxes_velocity'] = aligned_boxes[:, 6:8]
        info['gt_velocity'] = aligned_boxes[:, 6:8]
        
        if 'valid_flag' in info: info['valid_flag'] = info['valid_flag'][keep_indices]
        if 'num_lidar_pts' in info: info['num_lidar_pts'] = info['num_lidar_pts'][keep_indices]
        if 'num_radar_pts' in info: info['num_radar_pts'] = info['num_radar_pts'][keep_indices]
        
        info['gt_boxes_token'] = np.array([info['token']] * len(aligned_boxes))
        
        # # 🚨 核心修复：清理 nuScenes 路径，确保最终格式为 'nuscenes/samples/...'
        # old_path = info['lidar_path']
        # if old_path.startswith('data/nuscenes/'):
        #     info['lidar_path'] = old_path.replace('data/nuscenes/', 'nuscenes/', 1)
        # elif old_path.startswith('./data/nuscenes/'):
        #     info['lidar_path'] = old_path.replace('./data/nuscenes/', 'nuscenes/', 1)
        # elif not old_path.startswith('nuscenes/'):
        #     info['lidar_path'] = os.path.join('nuscenes', old_path)
        # 🚨 强行加上 data/nuscenes/ 前缀
        old_path = info['lidar_path']
        if old_path.startswith('samples/'):
            info['lidar_path'] = os.path.join('data/nuscenes', old_path)
        
        aligned_infos.append(info)
    return aligned_infos

def merge_datasets(split='train'):
    print(f"\n--- 开始合并 {split} 集 ---")
    if split == 'train':
        custom_pkl = 'data/custom/custom_infos_train.pkl'
        nusc_pkl = 'data/nuscenes/infos_train_01sweeps_withvelo_filter_True.pkl'
    else:
        custom_pkl = 'data/custom/custom_infos_val.pkl'
        nusc_pkl = 'data/nuscenes/infos_val_01sweeps_withvelo_filter_True.pkl'
        
    out_dir = 'data/mixed_dataset'
    os.makedirs(out_dir, exist_ok=True)
    
    with open(custom_pkl, 'rb') as f:
        custom_infos = pickle.load(f)
        
    with open(nusc_pkl, 'rb') as f:
        nusc_data = pickle.load(f)
        nusc_infos = nusc_data['infos'] if isinstance(nusc_data, dict) else nusc_data
        
    custom_infos_processed = process_custom_infos(custom_infos)
    nusc_infos_aligned = align_nusc_to_custom(nusc_infos)
    
    mixed_infos = custom_infos_processed + nusc_infos_aligned
    print(f"📊 Custom 帧数: {len(custom_infos_processed)}")
    print(f"📊 nuScenes 帧数 (过滤后): {len(nusc_infos_aligned)}")
    print(f"🎉 混合数据集总帧数: {len(mixed_infos)}")
    
    out_file = os.path.join(out_dir, f'mixed_infos_{split}.pkl')
    with open(out_file, 'wb') as f:
        pickle.dump(mixed_infos, f)
    print(f"✅ 保存至 {out_file}")

if __name__ == '__main__':
    merge_datasets('train')
    merge_datasets('val')