from det3d.core.bbox.box_np_ops import center_to_corner_box3d
import open3d as o3d
import argparse
import pickle 
import os
import numpy as np

def label2color(label):
    colors = [[204/255, 0, 0], [52/255, 101/255, 164/255],
    [245/255, 121/255, 0], [115/255, 210/255, 22/255]]

    return colors[label]

def corners_to_lines(qs, color=[204/255, 0, 0]):
    """ Draw 3d bounding box in image
        qs: (8,3) array of vertices for the 3d box in following order:
        7 -------- 4
       /|         /|
      6 -------- 5 .
      | |        | |
      . 3 -------- 0
      |/         |/
      2 -------- 1
    """
    idx = [(1,0), (5,4), (2,3), (6,7), (1,2), (5,6), (0,3), (4,7), (1,5), (0,4), (2,6), (3,7)]
    cl = [color for i in range(12)]
    
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(qs),
        lines=o3d.utility.Vector2iVector(idx),
    )
    line_set.colors = o3d.utility.Vector3dVector(cl)
    
    return line_set

# def plot_boxes(boxes, score_thresh):
#     visuals =[] 
#     num_det = boxes['scores'].shape[0]
#     for i in range(num_det):
#         score = boxes['scores'][i]
#         if score < score_thresh:
#             continue 

#         box = boxes['boxes'][i:i+1]
#         label = boxes['classes'][i]
#         corner = center_to_corner_box3d(box[:, :3], box[:, 3:6], box[:, -1])[0].tolist()
#         color = label2color(label)
#         visuals.append(corners_to_lines(corner, color))
#     return visuals


# if __name__ == '__main__':
#     parser = argparse.ArgumentParser(description="CenterPoint")
#     parser.add_argument('--path', help='path to visualization file', type=str)
#     parser.add_argument('--thresh', help='visualization threshold', type=float, default=0.3)
#     args = parser.parse_args()

#     with open(args.path, 'rb') as f:
#         data_dicts = pickle.load(f)

#     for data in data_dicts:
#         points = data['points']
#         detections = data['detections']

#         pcd = o3d.geometry.PointCloud()
#         pcd = o3d.geometry.PointCloud()
#         pcd.points = o3d.utility.Vector3dVector(points[:, :3])

#         visual = [pcd]
#         num_dets = detections['scores'].shape[0]
#         visual += plot_boxes(detections, args.thresh)

#         o3d.visualization.draw_geometries(visual)
def plot_boxes(boxes, score_thresh):
    visuals = [] 
    
    if isinstance(boxes, list):
        for task_result in boxes:
            visuals += plot_boxes(task_result, score_thresh)
        return visuals

    # 自动匹配键名
    box_key = 'boxes' if 'boxes' in boxes else 'box3d_lidar'
    score_key = 'scores' if 'scores' in boxes else 'scores'
    class_key = 'classes' if 'classes' in boxes else 'label_preds'

    if box_key not in boxes:
        return visuals

    # 🚨 修复核心：确保所有数据都是 NumPy 数组
    # 如果是 Tensor，转换成 numpy；如果是 numpy，保持不变
    def to_np(x):
        if hasattr(x, 'cpu'):
            return x.cpu().numpy()
        return x

    scores = to_np(boxes[score_key])
    boxes_np = to_np(boxes[box_key])
    classes_np = to_np(boxes[class_key])

    num_det = scores.shape[0]
    for i in range(num_det):
        score = scores[i]
        if score < score_thresh:
            continue 

        # 提取数据并确保是 float 类型
        box = boxes_np[i:i+1].astype(np.float32)
        label = int(classes_np[i])
        
        try:
            # 现在 box 是真正的 numpy 数组，box_np_ops 不会再报错
            # 这里的索引根据你之前的 9 维自定义数据：yaw 在最后一位
            corner = center_to_corner_box3d(box[:, :3], box[:, 3:6], box[:, -1])[0].tolist()
            color = label2color(label % 4) 
            visuals.append(corners_to_lines(corner, color))
        except Exception as e:
            print(f"生成框失败: {e}")
            
    return visuals

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="CenterPoint Visualization")
    parser.add_argument('--path', help='预测结果 prediction.pkl 的路径', type=str)
    parser.add_argument('--info', help='原始数据 custom_infos_val.pkl 的路径', type=str, 
                        default='data/custom/custom_infos_val.pkl')
    parser.add_argument('--pc_root', help='点云文件所在的根目录', type=str, 
                        default='data/custom')
    parser.add_argument('--thresh', help='显示阈值', type=float, default=0.1)
    args = parser.parse_args()

   # 1. 加载预测结果
    with open(args.path, 'rb') as f:
        prediction_dicts = pickle.load(f)

    # 2. 加载原始 info
    with open(args.info, 'rb') as f:
        loaded_data = pickle.load(f)
        
    # 🚨 修复逻辑：自动兼容 字典 或 列表 结构
    if isinstance(loaded_data, dict):
        val_infos = loaded_data['infos']
    else:
        val_infos = loaded_data # 如果直接是列表，就直接赋值

    # 建立映射表：token -> lidar_path
    token_to_path = {info['token']: info['lidar_path'] for info in val_infos}

    # 3. 遍历预测结果
    # 🚨 核心修复：如果 prediction_dicts 是字典 {token: detections, ...}
    if isinstance(prediction_dicts, dict):
        iterator = prediction_dicts.items()
    else:
        # 兼容列表格式 [{metadata: {token: xxx}, detections: xxx}, ...]
        iterator = []
        for d in prediction_dicts:
            t = d.get('metadata', {}).get('token', None)
            iterator.append((t, d.get('detections', d)))

    for token, detections in iterator:
        if token is None or token not in token_to_path:
            continue
            
        lidar_relative_path = token_to_path[token]
        
        # 🚨 路径修复逻辑：
        # 如果 lidar_relative_path 已经是 'data/custom/...'
        # 那么 args.pc_root 应该指向项目的根目录，即 '/home/jzyh/code/CenterPoint'
        full_pc_path = os.path.join(args.pc_root, lidar_relative_path)

        if not os.path.exists(full_pc_path):
            # 增加一个备选逻辑：如果拼出来的路径不对，尝试直接作为绝对路径
            if os.path.exists(lidar_relative_path):
                full_pc_path = lidar_relative_path
            else:
                print(f"Error: Point cloud file not found at {full_pc_path}")
                continue

        # 🚨 针对 .pcd 文件的读取修复：
        try:
            # 直接使用 Open3D 读取 .pcd 文件
            pcd = o3d.io.read_point_cloud(full_pc_path)
            if pcd.is_empty():
                raise ValueError("PCD file is empty or format not supported")
        except Exception as e:
            print(f"Failed to read PCD {full_pc_path}: {e}")
            continue
        
        # 这里的颜色可以调浅一点，方便看清框
        pcd.paint_uniform_color([0.4, 0.4, 0.4]) 

        visual = [pcd]
        
        if isinstance(detections, dict) and 'detections' in detections:
            boxes_data = detections['detections']
        else:
            boxes_data = detections
            
        # 传入修复后的绘图函数
        visual += plot_boxes(boxes_data, args.thresh)

        # 打印调试信息，确认是否真的抓到了框
        actual_boxes_count = len(visual) - 1
        print(f"Token: {token} | 绘制框数量: {actual_boxes_count}")

        # 1. 创建可视化器
        vis = o3d.visualization.Visualizer()
        # 🚨 关键：开启 headless 渲染模式（如果环境支持）
        vis.create_window(visible=False) 
        
        for v in visual:
            vis.add_geometry(v)
            
        # 2. 设置视角（可选，默认是 BEV 视角附近）
        ctr = vis.get_view_control()
        # 你可以在这里调整视角，或者直接用默认视角
        
        vis.poll_events()
        vis.update_renderer()
        
        # 3. 创建保存图片的目录
        save_dir = os.path.join(args.pc_root, "vis_results_png")
        os.makedirs(save_dir, exist_ok=True)
        
        # 4. 截取屏幕并保存
        img_name = f"{token}.png"
        save_path = os.path.join(save_dir, img_name)
        vis.capture_screen_image(save_path)
        
        print(f"✅ 图片已保存至: {save_path}")
        
        vis.destroy_window()
        # ---------------------------------