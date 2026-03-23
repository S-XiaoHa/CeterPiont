import pickle
import argparse
import numpy as np
from collections import defaultdict
from scipy.spatial.distance import cdist

def calculate_ap(recalls, precisions):
    """VOC 风格的 AP 计算"""
    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(precisions.size - 1, 0, -1):
        precisions[i - 1] = np.maximum(precisions[i - 1], precisions[i])
    indices = np.where(recalls[1:] != recalls[:-1])[0]
    ap = np.sum((recalls[indices + 1] - recalls[indices]) * precisions[indices + 1])
    return ap

def normalize_angle(angle):
    """将角度标准化到 [-pi, pi]"""
    return (angle + np.pi) % (2 * np.pi) - np.pi

def main(args):
    print("正在加载预测结果和真值...")
    with open(args.pred_path, 'rb') as f:
        preds = pickle.load(f)
    
    with open(args.info_path, 'rb') as f:
        infos_data = pickle.load(f)
        infos = infos_data['infos'] if isinstance(infos_data, dict) else infos_data

    # 建立 Token 映射
    gt_dict = {info['token']: {'boxes': info['gt_boxes'], 'names': info['gt_names']} for info in infos}

    # 类别映射字典
    idx_to_class = {0: 'car', 1: 'truck', 2: 'bus', 3: 'bicycle', 4: 'pedestrian'}
    dist_ths = [0.5, 1.0, 2.0, 4.0]
    
    # 存储各个阈值下的匹配结果和 TP 误差
    class_results = {cls: {th: [] for th in dist_ths} for cls in idx_to_class.values()}
    tp_errors = {cls: {'trans': [], 'scale': [], 'orient': []} for cls in idx_to_class.values()}
    gt_counts = defaultdict(int)

    pred_iter = preds.items() if isinstance(preds, dict) else \
               [(d.get('metadata', {}).get('token'), d.get('detections', d)) for d in preds]

    print("开始多阈值匹配与误差分析...")
    
    for token, pred in pred_iter:
        if token not in gt_dict: continue
            
        gt_boxes = gt_dict[token]['boxes']
        gt_names = gt_dict[token]['names']
        for name in gt_names: gt_counts[name] += 1

        if len(gt_boxes) == 0: continue

        # 解析预测结果并自适应键名
        det = pred['detections'] if 'detections' in pred else pred
        box_key = 'box3d_lidar' if 'box3d_lidar' in det else 'boxes'
        class_key = 'label_preds' if 'label_preds' in det else 'classes'
        
        if box_key not in det or len(det[box_key]) == 0: continue

        pred_boxes = det[box_key] if isinstance(det[box_key], np.ndarray) else det[box_key].cpu().numpy()
        pred_scores = det['scores'] if isinstance(det['scores'], np.ndarray) else det['scores'].cpu().numpy()
        pred_classes = det[class_key] if isinstance(det[class_key], np.ndarray) else det[class_key].cpu().numpy()

        for cls_idx, cls_name in idx_to_class.items():
            p_mask = (pred_classes == cls_idx)
            g_mask = (gt_names == cls_name)

            c_p_boxes, c_p_scores = pred_boxes[p_mask], pred_scores[p_mask]
            c_g_boxes = gt_boxes[g_mask]

            if len(c_p_boxes) == 0: continue
            if len(c_g_boxes) == 0:
                for score in c_p_scores:
                    for th in dist_ths: class_results[cls_name][th].append((score, 0))
                continue

            # 计算 2D 距离矩阵
            dists = cdist(c_p_boxes[:, :2], c_g_boxes[:, :2])
            sort_inds = np.argsort(-c_p_scores)
            
            # 为每个距离阈值计算匹配
            for th in dist_ths:
                gt_matched = np.zeros(len(c_g_boxes), dtype=bool)
                for p_idx in sort_inds:
                    score = c_p_scores[p_idx]
                    min_dist_idx = np.argmin(dists[p_idx])
                    min_dist = dists[p_idx, min_dist_idx]
                    
                    if min_dist < th and not gt_matched[min_dist_idx]:
                        gt_matched[min_dist_idx] = True
                        class_results[cls_name][th].append((score, 1))
                        
                        # 仅在 2.0m 阈值下收集 TP 误差指标 (模仿 nuScenes 标准)
                        if th == 2.0:
                            p_b, g_b = c_p_boxes[p_idx], c_g_boxes[min_dist_idx]
                            
                            # 1. Translation Error (2D distance)
                            tp_errors[cls_name]['trans'].append(min_dist)
                            
                            # 2. Scale Error (1 - aligned 3D IoU proxy)
                            # 提取长宽高 (通常是 3:6)
                            p_dim, g_dim = p_b[3:6], g_b[3:6]
                            scale_err = 1.0 - np.prod(np.minimum(p_dim, g_dim)) / np.prod(np.maximum(p_dim, g_dim))
                            tp_errors[cls_name]['scale'].append(abs(scale_err))
                            
                            # 3. Orientation Error (Yaw difference)
                            # Yaw 偏航角通常在最后一位
                            p_yaw, g_yaw = p_b[-1], g_b[-1]
                            yaw_diff = abs(normalize_angle(p_yaw - g_yaw))
                            # 考虑物体的对称性 (0 和 pi 是同一个朝向)
                            yaw_diff = min(yaw_diff, np.pi - yaw_diff) if yaw_diff > np.pi/2 else yaw_diff
                            tp_errors[cls_name]['orient'].append(yaw_diff)
                    else:
                        class_results[cls_name][th].append((score, 0))

    # 打印最终表格
    print("\n" + "="*95)
    header = f"{'Class':<12} | {'mAP':<6} | {'AP@0.5m':<7} | {'AP@1.0m':<7} | {'AP@2.0m':<7} | {'AP@4.0m':<7} | {'TransErr':<8} | {'ScaleErr':<8} | {'OrientErr':<9}"
    print(header)
    print("-" * 95)
    
    overall_maps = []
    
    for cls_name in idx_to_class.values():
        if gt_counts[cls_name] == 0: continue
            
        aps = []
        for th in dist_ths:
            results = class_results[cls_name][th]
            if len(results) == 0:
                aps.append(0.0)
                continue
            
            results.sort(key=lambda x: x[0], reverse=True)
            _, matches = zip(*results)
            matches = np.array(matches)
            
            tps = np.cumsum(matches)
            fps = np.cumsum(1 - matches)
            
            precisions = tps / (tps + fps + 1e-16)
            recalls = tps / gt_counts[cls_name]
            aps.append(calculate_ap(recalls, precisions) * 100) # 转换为百分比
            
        mean_ap = np.mean(aps)
        overall_maps.append(mean_ap)
        
        # 计算平均误差
        t_err = np.mean(tp_errors[cls_name]['trans']) if tp_errors[cls_name]['trans'] else 1.0
        s_err = np.mean(tp_errors[cls_name]['scale']) if tp_errors[cls_name]['scale'] else 1.0
        o_err = np.mean(tp_errors[cls_name]['orient']) if tp_errors[cls_name]['orient'] else 1.0
        
        row = f"{cls_name:<12} | {mean_ap:>5.2f}  | {aps[0]:>6.2f}  | {aps[1]:>6.2f}  | {aps[2]:>6.2f}  | {aps[3]:>6.2f}  | {t_err:>6.3f}   | {s_err:>6.3f}   | {o_err:>6.3f}"
        print(row)
        
    print("-" * 95)
    print(f"Overall mAP: {np.mean(overall_maps):.2f}")
    print("=" * 95)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred_path', type=str, required=True, help='prediction.pkl 路径')
    parser.add_argument('--info_path', type=str, default='data/custom/custom_infos_val.pkl')
    args = parser.parse_args()
    main(args)