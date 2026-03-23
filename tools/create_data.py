import copy
from pathlib import Path
import pickle

import fire, os

from det3d.datasets.nuscenes import nusc_common as nu_ds
from det3d.datasets.utils.create_gt_database import create_groundtruth_database
from det3d.datasets.waymo import waymo_common as waymo_ds
import custom_converter_mit
def custom_data_prep(root_path, info_prefix, out_dir=None):
    """
    处理 Custom 数据集
    """
    print("Step 1: 正在生成自定义数据的 .pkl info 文件...")
    custom_converter_mit.create_custom_infos(
        root_path=root_path,
        info_prefix=info_prefix
    )

    print("Step 2: 正在生成 GT Database...")
    # 注意这里的传参，一定要对齐 CenterPoint 的格式
    create_groundtruth_database(
        dataset_class_name="NUSC",  # 对应上面 dataset_name_map 里的键
        data_path=root_path,
        info_path=f"{root_path}/{info_prefix}_infos_train.pkl", # 指定刚才生成的 info 文件路径
        nsweeps=1 # 如果你没有用到多帧融合，直接设为1
    )

def nuscenes_data_prep(root_path, version, nsweeps=10, filter_zero=True, virtual=False):
    nu_ds.create_nuscenes_infos(root_path, version=version, nsweeps=nsweeps, filter_zero=filter_zero)
    if version == 'v1.0-trainval':
        create_groundtruth_database(
            "NUSC",
            root_path,
            Path(root_path) / "infos_train_{:02d}sweeps_withvelo_filter_{}.pkl".format(nsweeps, filter_zero),
            nsweeps=nsweeps,
            virtual=virtual
        )

def waymo_data_prep(root_path, split, nsweeps=1):
    waymo_ds.create_waymo_infos(root_path, split=split, nsweeps=nsweeps)
    if split == 'train': 
        create_groundtruth_database(
            "WAYMO",
            root_path,
            Path(root_path) / "infos_train_{:02d}sweeps_filter_zero_gt.pkl".format(nsweeps),
            used_classes=['VEHICLE', 'CYCLIST', 'PEDESTRIAN'],
            nsweeps=nsweeps
        )
    

if __name__ == "__main__":
    fire.Fire()


