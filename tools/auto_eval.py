import os
import time
import glob
import subprocess

# ==================== 配置区域 ====================
WORK_DIR = "work_dirs/custom_no_aug1"  # 确保这里是你正在训练的目录
CONFIG = "configs/nusc/voxelnet/nusc_centerpoint_voxelnet_0075voxel_fix_bn_z.py"
INFO_PATH = "data/custom/custom_infos_val.pkl"
EVAL_SCRIPT = "tools/custom_eval.py"

LOG_FILE = os.path.join(WORK_DIR, "auto_eval_map.log")
POLL_INTERVAL = 60  
# ==================================================

def get_epoch_from_name(filename):
    try:
        base = os.path.basename(filename)
        epoch = int(base.split('_')[1].split('.')[0])
        return epoch
    except:
        return -1

def main():
    print(f"👀 启动旁路评估引擎！正在监听目录: {WORK_DIR}")
    print(f"📝 评估结果将实时汇总至: {LOG_FILE}\n")
    
    evaluated_ckpts = set()

    while True:
        pth_files = glob.glob(os.path.join(WORK_DIR, "epoch_*.pth"))
        pth_files.sort(key=get_epoch_from_name)

        for ckpt in pth_files:
            if ckpt not in evaluated_ckpts:
                # 🚨 核心修复：一发现就立刻加入集合，防止不管失败与否无限死循环！
                evaluated_ckpts.add(ckpt)
                
                # 🚨 等待 10 秒，确保 PyTorch 已经把这个大文件完整写到了硬盘上
                print(f"\n" + "="*60)
                print(f"🎯 捕获新权重: {os.path.basename(ckpt)}，等待 10s 确保写入完成...")
                time.sleep(10)

                epoch_num = get_epoch_from_name(ckpt)
                print("="*60)

                # 每次推理前，清理掉旧的预测文件，防止读到脏数据
                pred_path = os.path.join(WORK_DIR, "prediction.pkl")
                if os.path.exists(pred_path):
                    os.remove(pred_path)

                print("⏳ 正在调用 单 卡进行前向推理 (请耐心等待数分钟)...")

                # 记录详细的推理日志到文件，不再吞掉报错
                infer_log_file = os.path.join(WORK_DIR, f"infer_epoch_{epoch_num}.log")
                # 设置环境变量，强制评估脚本只看得到 0 号卡
                # 并将 nproc_per_node 改为 1
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = "0"
                
                test_cmd = [
                    "python", "-m", "torch.distributed.launch", 
                    "--nproc_per_node=1", 
                    "--master_port=29505", 
                    "tools/dist_test.py", CONFIG, 
                    "--work_dir", WORK_DIR, 
                    "--checkpoint", ckpt
                ]

                # 🚨 核心修复 2：把原本吞掉的报错写进文件里
                with open(infer_log_file, "w") as f:
                    # 传入 env 限制显卡使用
                    subprocess.run(test_cmd, stdout=f, stderr=subprocess.STDOUT, env=env)

                if not os.path.exists(pred_path):
                    print(f"❌ Epoch {epoch_num} 推理异常，未生成 prediction.pkl。")
                    print(f"🔍 请打开文件查看具体报错原因：{infer_log_file}") # 引导你去看真实报错
                    continue


                print("📊 推理完毕，正在计算 mAP 指标...")
                eval_cmd = [
                    "python", EVAL_SCRIPT, 
                    "--pred_path", pred_path, 
                    "--info_path", INFO_PATH
                ]
                
                result = subprocess.run(eval_cmd, capture_output=True, text=True)
                print(result.stdout)

                with open(LOG_FILE, "a") as f:
                    f.write(f"\n{'='*25} Epoch {epoch_num} {'='*25}\n")
                    f.write(result.stdout)
                    
                print(f"✅ Epoch {epoch_num} 评估彻底完成，结果已归档。")

        time.sleep(POLL_INTERVAL)

if __name__ == "__main__":
    main()