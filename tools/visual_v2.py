import os
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import open3d as o3d # 仅用于读取 .pcd 文件头

def label2color(label):
    # 类别颜色映射：车(红), 大车(蓝), 自行车(橙), 行人(绿)
    colors = ['#e6194b', '#4363d8', '#f58231', '#3cb44b']
    return colors[label % len(colors)]

def get_bev_lines(box):
    """
    根据 [x, y, z, dx, dy, dz, ..., yaw] 生成 BEV 视角的四个顶点坐标
    """
    x, y, z, dx, dy, dz = box[:6]
    yaw = box[-1] # 假设 yaw 在最后一位
    
    # 旋转矩阵 (2D)
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    rot_mat = np.array([
        [cos_yaw, -sin_yaw],
        [sin_yaw,  cos_yaw]
    ])
    
    # 原始 4 个角点 (以中心为原点)
    corners = np.array([
        [ dx/2,  dy/2],
        [ dx/2, -dy/2],
        [-dx/2, -dy/2],
        [-dx/2,  dy/2]
    ])
    
    # 旋转和平移
    rotated_corners = corners @ rot_mat.T
    rotated_corners += np.array([x, y])
    
    return rotated_corners

def plot_bev_results(token, points, boxes_data, score_thresh, save_path):
    plt.figure(figsize=(12, 12), dpi=100)
    plt.style.use('dark_background')
    
    # 1. 绘制点云 (BEV 视角)
    # 限制范围，防止长尾点云导致缩放过小
    mask = (np.abs(points[:, 0]) < 60) & (np.abs(points[:, 1]) < 60)
    plt.scatter(points[mask, 0], points[mask, 1], s=0.1, c='white', alpha=0.5)
    
    # 2. 绘制预测框
    # 处理 CenterPoint 任务列表结构
    if isinstance(boxes_data, list):
        actual_boxes = boxes_data
    else:
        # 自动识别键名
        box_key = 'box3d_lidar' if 'box3d_lidar' in boxes_data else 'boxes'
        if box_key in boxes_data:
            actual_boxes = [boxes_data] # 封装成列表统一处理
        else:
            actual_boxes = []

    box_count = 0
    for task in actual_boxes:
        # 兼容 Tensor 和 Numpy
        def to_np(x): return x.cpu().numpy() if hasattr(x, 'cpu') else x
        
        b_key = 'box3d_lidar' if 'box3d_lidar' in task else 'boxes'
        s_key = 'scores'
        c_key = 'label_preds' if 'label_preds' in task else 'classes'
        
        if b_key not in task: continue
        
        preds = to_np(task[b_key])
        scores = to_np(task[s_key])
        classes = to_np(task[c_key])
        
        for i in range(len(scores)):
            if scores[i] < score_thresh:
                continue
            
            box = preds[i]
            rect = get_bev_lines(box)
            color = label2color(int(classes[i]))
            
            # 画框
            polygon = Polygon(rect, fill=False, edgecolor=color, linewidth=2)
            plt.gca().add_patch(polygon)
            
            # 画方向箭头 (从中心指向前方边缘中点)
            head_center = (rect[0] + rect[1]) / 2
            plt.arrow(box[0], box[1], head_center[0]-box[0], head_center[1]-box[1], 
                      color=color, head_width=0.5, length_includes_head=True)
            box_count += 1

    plt.xlim(-60, 60)
    plt.ylim(-60, 60)
    plt.title(f"Token: {token} | Det: {box_count} (Thresh: {score_thresh})")
    plt.axis('off')
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    return box_count

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', type=str, required=True, help='prediction.pkl 路径')
    parser.add_argument('--info', type=str, default='data/custom/custom_infos_val.pkl')
    parser.add_argument('--pc_root', type=str, default='/home/jzyh/code/CenterPoint')
    parser.add_argument('--thresh', type=float, default=0.1)
    args = parser.parse_args()

    # 加载结果
    with open(args.path, 'rb') as f:
        prediction_dicts = pickle.load(f)
    with open(args.info, 'rb') as f:
        loaded_data = pickle.load(f)
    
    val_infos = loaded_data['infos'] if isinstance(loaded_data, dict) else loaded_data
    token_to_path = {info['token']: info['lidar_path'] for info in val_infos}

    # 处理迭代器
    iterator = prediction_dicts.items() if isinstance(prediction_dicts, dict) else \
               [(d.get('metadata', {}).get('token'), d.get('detections', d)) for d in prediction_dicts]

    save_dir = os.path.join(args.pc_root, "vis_results_bev")
    os.makedirs(save_dir, exist_ok=True)
    print(f"开始离线渲染 BEV 图片至: {save_dir}")

    for token, detections in iterator:
        if not token or token not in token_to_path: continue
        
        pc_path = os.path.join(args.pc_root, token_to_path[token])
        if not os.path.exists(pc_path): continue

        # 加载点云
        try:
            pcd = o3d.io.read_point_cloud(pc_path)
            points = np.asarray(pcd.points)
        except: continue

        save_path = os.path.join(save_dir, f"{token}.png")
        count = plot_bev_results(token, points, detections, args.thresh, save_path)
        print(f"Saved: {token}.png | Detected: {count}")