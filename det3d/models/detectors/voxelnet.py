from ..registry import DETECTORS
from .single_stage import SingleStageDetector
from det3d.torchie.trainer import load_checkpoint
import torch 
from copy import deepcopy 

@DETECTORS.register_module
class VoxelNet(SingleStageDetector):
    def __init__(
        self,
        reader,
        backbone,
        neck,
        bbox_head,
        train_cfg=None,
        test_cfg=None,
        pretrained=None,
    ):
        super(VoxelNet, self).__init__(
            reader, backbone, neck, bbox_head, train_cfg, test_cfg, pretrained
        )
        
    def extract_feat(self, data):
        if 'voxels' not in data:
            output = self.reader(data['points'])    
            voxels, coors, shape = output 

            data = dict(
                features=voxels,
                coors=coors,
                batch_size=len(data['points']),
                input_shape=shape,
                voxels=voxels
            )
            input_features = voxels
        else:
            data = dict(
                features=data['voxels'],
                num_voxels=data["num_points"],
                coors=data["coordinates"],
                batch_size=len(data['points']),
                input_shape=data["shape"][0],
            )
            input_features = self.reader(data["features"], data['num_voxels'])

        x, voxel_feature = self.backbone(
                input_features, data["coors"], data["batch_size"], data["input_shape"]
            )

        if self.with_neck:
            x = self.neck(x)

        return x, voxel_feature

    def forward(self, example, return_loss=True, **kwargs):
        # # ================== 【高清可视化：CenterPoint 训练数据检查】 ==================
        # if self.training:
        #     import torch.distributed as dist
        #     # 兼容单卡和多卡，确保只有主进程画图
        #     is_main_process = not dist.is_initialized() or dist.get_rank() == 0
        #     if is_main_process:
        #         if not hasattr(self, '_input_vis_count'): self._input_vis_count = 0
        #         self._input_vis_count += 1
                
        #         # 控制画图频率，这里设为前 10 个 step 画图，防止拖慢训练
        #         if self._input_vis_count <= 10:
        #             try:
        #                 import matplotlib
        #                 matplotlib.use('Agg')  # 防止 Linux 下没有图形界面导致卡死报错
        #                 import matplotlib.pyplot as plt
        #                 import os
        #                 import numpy as np
                        
        #                 save_dir = "work_dirs/input_vis2"
        #                 os.makedirs(save_dir, exist_ok=True)
                        
        #                 # 1. 提取点云 (CenterPoint 兼容处理)
        #                 pts_list = example['points']
        #                 if isinstance(pts_list, list):
        #                     pc_data = pts_list[0].detach().cpu().numpy()
        #                 else:
        #                     # det3d 的点云可能拼成了一个大 tensor，第一列是 batch_idx
        #                     pc_data = pts_list[pts_list[:, 0] == 0].detach().cpu().numpy()
        #                     if pc_data.shape[1] > 4: 
        #                         pc_data = pc_data[:, 1:] # 剥离 batch_idx
                        
        #                 # 2. 提取 GT Boxes (👉 核心修改：适配 CenterPoint 的 gt_boxes_and_cls)
        #                 if 'gt_boxes_and_cls' in example:
        #                     gt_boxes_tensor = example['gt_boxes_and_cls']
        #                     if isinstance(gt_boxes_tensor, list):
        #                         gt_boxes = gt_boxes_tensor[0].detach().cpu().numpy()
        #                     else:
        #                         # 通常形如 [B, max_objs, dim]
        #                         gt_boxes = gt_boxes_tensor[0].detach().cpu().numpy()
        #                 else:
        #                     raise KeyError(f"在 example 中找不到 GT Boxes，当前的 keys 是: {list(example.keys())}")
                        
        #                 # 过滤掉空的 pad 框 (通常 padding 的地方全是 0)
        #                 valid_mask = np.abs(gt_boxes[:, :6]).sum(axis=-1) > 0
        #                 gt_boxes = gt_boxes[valid_mask]

        #                 # 3. 提取 Token 文件名
        #                 current_filename = "unknown"
        #                 if 'metadata' in example and len(example['metadata']) > 0:
        #                     current_filename = example['metadata'][0].get('token', 'unknown')

        #                 # === 开始画图 ===
        #                 plt.figure(figsize=(15, 15), facecolor='black') 
        #                 ax = plt.gca()
        #                 ax.set_facecolor('black')
                        
        #                 mask = (np.abs(pc_data[:, 0]) < 80) & (np.abs(pc_data[:, 1]) < 80)
        #                 points_filtered = pc_data[mask]
                        
        #                 if len(points_filtered) > 50000:
        #                     choice = np.random.choice(len(points_filtered), 50000, replace=False)
        #                     points_filtered = points_filtered[choice]
                            
        #                 ax.scatter(points_filtered[:, 0], points_filtered[:, 1], 
        #                            s=0.2, c='white', alpha=0.6, linewidths=0)
                        
        #                 for box in gt_boxes:
        #                     # CenterPoint 通常格式：x, y, z, dx/l, dy/w, dz/h, vx, vy, yaw
        #                     # x, y, z, dx, dy, dz = box[:6]
        #                     x, y, z, dx, dy, dz, yaw_cw = box[:7]
                            
        #                     # yaw_cw = box[8]  # 👉 修复手误：定义 yaw_cw，对应后面的变量
        #                     yaw_vis = yaw_cw  # 视觉取反，适配绘图习惯
                            
        #                     c = np.cos(yaw_vis)
        #                     s = np.sin(yaw_vis)
        #                     R = np.array([[c, -s], [s, c]])
                            
        #                     l, w = dx, dy
        #                     corners = np.array([
        #                         [l/2, w/2], [l/2, -w/2], [-l/2, -w/2], [-l/2, w/2]
        #                     ])
                            
        #                     corners_rot = np.dot(corners, R.T) + np.array([x, y])
        #                     corners_plot = np.vstack([corners_rot, corners_rot[0]])
                            
        #                     ax.plot(corners_plot[:, 0], corners_plot[:, 1], 'lime', linewidth=1.5)
                            
        #                     arrow_len = l / 2
        #                     ax.arrow(x, y, c * arrow_len, s * arrow_len, 
        #                              color='red', width=0.2, head_width=0.5)

        #                 ax.set_title(f"CenterPoint Step {self._input_vis_count}\nToken: {current_filename}\n(Note: Contains Augmentation)", color='white')
        #                 ax.axis('equal')
        #                 ax.set_xlim(-60, 60)
        #                 ax.set_ylim(-60, 60)
        #                 ax.grid(True, color='gray', linestyle='--', alpha=0.2)
        #                 plt.tick_params(colors='white')
                        
        #                 save_path = os.path.join(save_dir, f"vis_{self._input_vis_count:05d}_{current_filename}.png")
        #                 plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='black')
        #                 plt.close()
        #                 print(f"[Vis HD] Saved to {save_path}")
                        
        #             except Exception as e:
        #                 print(f"[Vis Error] {e}")
        # # ======================================================================
        x, _ = self.extract_feat(example)
        preds, _ = self.bbox_head(x)

        if return_loss:
            return self.bbox_head.loss(example, preds, self.test_cfg)
        else:
            return self.bbox_head.predict(example, preds, self.test_cfg)

    def forward_two_stage(self, example, return_loss=True, **kwargs):
        x, voxel_feature = self.extract_feat(example)
        bev_feature = x 
        preds, final_feat = self.bbox_head(x)

        if return_loss:
            # manual deepcopy ...
            new_preds = []
            for pred in preds:
                new_pred = {} 
                for k, v in pred.items():
                    new_pred[k] = v.detach()
                new_preds.append(new_pred)

            boxes = self.bbox_head.predict(example, new_preds, self.test_cfg)

            return boxes, bev_feature, voxel_feature, final_feat, self.bbox_head.loss(example, preds, self.test_cfg)
        else:
            boxes = self.bbox_head.predict(example, preds, self.test_cfg)
            return boxes, bev_feature, voxel_feature, final_feat, None 