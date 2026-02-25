from pathlib import Path

#---->
import yaml
from addict import Dict
import shutil

def read_yaml(fpath=None):
    with open(fpath, mode="r") as file:
        yml = yaml.load(file, Loader=yaml.Loader)
        return Dict(yml)

import os
from pytorch_lightning import loggers as pl_loggers


import os
from collections.abc import Mapping

def build_model_suffix(cfg, max_len: int = 200, blacklist=None) -> str:
    """
    根据 cfg.Model 自动构造一个后缀字符串，避免手动维护 key 列表。
    规则：
      - 遍历 Model 里的所有字段
      - 只保留 bool / int / float / str
      - 字符串如果像路径，只取 basename
      - 按 key 排序，拼成 "__k1-v1_k2-v2_..."
      - 支持 key 黑名单，例如 name, dataset_name, text_prompt_path 等
    """
    if not hasattr(cfg, "Model"):
        return ""

    m = cfg.Model

    # 默认黑名单：这些字段的变化通常不希望体现在日志后缀里
    default_blacklist = {
        "name",
        "n_classes",
        "survival",
        "dim_in",
        "emb_dim",
        "text_prompt_path",
        "dataset_name",
        # "concept_weight",
        # "w_er",
        # "w_clst",
        # "w_concept_clst",
        # "use_instance_prompt",
        # "use_cross_attn",
        # "use_ot_loss"
    }

    # 合并用户自定义黑名单（如果有）
    if blacklist is None:
        blacklist = default_blacklist
    else:
        blacklist = set(default_blacklist) | set(blacklist)

    # addict.Dict / dict / OmegaConf.DictConfig 等
    if isinstance(m, Mapping):
        items = m.items()
    else:
        # 兜底：枚举非私有属性
        items = []
        for k in dir(m):
            if k.startswith("_"):
                continue
            if k in blacklist:
                continue
            v = getattr(m, k)
            if callable(v):
                continue
            items.append((k, v))

    parts = []
    for k, v in items:
        if k in blacklist:
            continue
        if v is None:
            continue

        # 跳过复杂结构
        if isinstance(v, (list, tuple, set, dict)):
            continue

        # 类型归一化
        if isinstance(v, bool):
            v_str = str(int(v))           # True/False -> 1/0
        elif isinstance(v, (int, float)):
            v_str = str(v)
        elif isinstance(v, str):
            v_str = v.strip()
            # 看起来像路径的话，只取最后一段
            if "/" in v_str or "\\" in v_str:
                v_str = v_str.rstrip("/\\").split("/")[-1].split("\\")[-1]
            v_str = v_str.replace(" ", "")
            if not v_str:
                continue
        else:
            continue

        parts.append(f"{k}-{v_str}")

    if not parts:
        return ""

    parts.sort()
    suffix = "_".join(parts)

    # 太长就 hash 一下，避免路径爆炸
    if len(suffix) > max_len:
        import hashlib
        digest = hashlib.md5(suffix.encode("utf-8")).hexdigest()[:8]
        suffix = "__" + digest

    return suffix


def load_loggers(cfg, use_suffix=True):
    'log_path: /multi_scale/logs/ config: "BLCA/AMIL.yaml" '

    '''
    os.path.split(configs/prog/BLCA/AMIL/AMIL.yaml)-->('configs/prog/BLCA/AMIL', 'AMIL.yaml')
    suvival/BLCA/AMIL/AMIL.yaml
    os.path.split(cfg.config)[0]: BLCA
    os.path.split(cfg.config)[1]: AMIL
    os.path.split(cfg.config)[2][:-5]: AMIL
    '''
    log_path = cfg.General.log_path
    os.makedirs(log_path, exist_ok=True)

    # os.path.split(cfg.config)[0]: 'configs/prog/BLCA/AMIL'
    task = os.path.split(cfg.config)[0].split('/')[1]  # prog
    dataset_name = os.path.split(cfg.config)[0].split('/')[2]  # BLCA
    model_name = os.path.split(cfg.config)[0].split('/')[3]   # AMIL

    base_version_identifier  = os.path.split(cfg.config)[1][:-5] # AMIL.yaml -> AMIL

    # 根据 use_suffix 参数决定是否添加后缀
    if use_suffix:
        model_suffix = build_model_suffix(cfg)
        version_identifier = base_version_identifier + model_suffix
    else:
        version_identifier = base_version_identifier

    cfg.log_path = os.path.join(log_path, task, dataset_name, model_name, version_identifier, f'Seed{cfg.General.seed}', f'fold{cfg.Data.fold}')

    print(f'---->Log dir: {cfg.log_path}')

    # ---->TensorBoard
    tb_logger = pl_loggers.TensorBoardLogger(
        os.path.join(log_path, task, dataset_name, model_name, version_identifier),
        name=f'Seed{cfg.General.seed}', version=f'fold{cfg.Data.fold}',
        log_graph=True, default_hp_metric=False
    )

    # ---->CSV
    csv_logger = pl_loggers.CSVLogger(
        os.path.join(log_path, task, dataset_name, model_name, version_identifier),
        name=f'Seed{cfg.General.seed}', version=f'fold{cfg.Data.fold}'
    )

    return [tb_logger, csv_logger]

def load_log_path(cfg):
    '''
    支持两种路径格式:
    1. prog/BLCA/AMIL/AMIL.yaml
    2. BLCA/AMIL/AMIL.yaml (兼容旧格式)
    '''
    log_path = cfg.General.log_path
    os.makedirs(log_path, exist_ok=True)

    # 分割配置路径
    path_parts = cfg.config.split('/')
    
    # 支持两种路径格式
    if len(path_parts) >= 4:
        # 新格式: task/dataset/model/file.yaml
        task = path_parts[0]           # prog 或 cls
        dataset_name = path_parts[1]   # BLCA
        model_name = path_parts[2]     # AMIL
        config_file = path_parts[3]    # AMIL.yaml
    else:
        # 旧格式: dataset/model/file.yaml
        task = cfg.task if hasattr(cfg, 'task') else 'prog'
        dataset_name = path_parts[0]   # BLCA
        model_name = path_parts[1]     # AMIL
        config_file = path_parts[2]    # AMIL.yaml
    
    version_identifier = os.path.splitext(config_file)[0]  # AMIL.yaml -> AMIL

    log_path = os.path.join(log_path, task, dataset_name, model_name, version_identifier, f'Seed{cfg.General.seed}')
    print(f'---->Log dir: {log_path}')

    return log_path

import logging

def get_logger(name=__name__, level=logging.INFO) -> logging.Logger:
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    logger = logging.getLogger(name)
    logger.setLevel(level)

    for level in (
            "debug",
            "info",
            "warning",
            "error",
            "exception",
            "fatal",
            "critical",
    ):
        setattr(logger, level, getattr(logger, level))

    return logger

# ---->Callback
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping

def load_callbacks(cfg):
    Mycallbacks = []
    # Make output path
    output_path = cfg.log_path
    os.makedirs(output_path, exist_ok=True)

    # Monitor metric for progression task
    monitor_metric = 'val_loss'

    early_stop_callback = EarlyStopping(
        monitor=monitor_metric,
        min_delta=0.00,
        patience=cfg.General.patience,
        verbose=True,
        mode='max' if monitor_metric == 'val_acc' else 'min'
    )
    Mycallbacks.append(early_stop_callback)

    if cfg.General.server == 'train':
        Mycallbacks.append(ModelCheckpoint(
            monitor=monitor_metric,
            dirpath=output_path,
            filename='{epoch:02d}-{' + monitor_metric + ':.4f}',
            verbose=True,
            save_last=True,
            save_top_k=1,
            mode='max' if monitor_metric == 'val_acc' else 'min',
            save_weights_only=True
        ))

    return Mycallbacks

#---->
import torch.nn as nn
def initialize_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            m.bias.data.zero_()
        
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

#---->loss
import torch
def ce_loss(hazards, S, Y, c, alpha=0.4, eps=1e-7):
    batch_size = len(Y)
    Y = Y.view(batch_size, 1) # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float() #censorship status, 0 or 1
    if S is None:
        S = torch.cumprod(1 - hazards, dim=1) # surival is cumulative product of 1 - hazards
    # without padding, S(0) = S[0], h(0) = h[0]
    # after padding, S(0) = S[1], S(1) = S[2], etc, h(0) = h[0]
    #h[y] = h(1)
    #S[1] = S(1)
    S_padded = torch.cat([torch.ones_like(c), S], 1)
    reg = -(1 - c) * (torch.log(torch.gather(S_padded, 1, Y)+eps) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps)))
    ce_l = - c * torch.log(torch.gather(S, 1, Y).clamp(min=eps)) - (1 - c) * torch.log(1 - torch.gather(S, 1, Y).clamp(min=eps))
    loss = (1-alpha) * ce_l + alpha * reg
    loss = loss.mean()
    return loss

class CrossEntropySurvLoss(object):
    def __init__(self, alpha=0.15):
        self.alpha = alpha

    def __call__(self, hazards, S, Y, c, alpha=None): 
        if alpha is None:
            return ce_loss(hazards, S, Y, c, alpha=self.alpha)
        else:
            return ce_loss(hazards, S, Y, c, alpha=alpha)


# divide continuous time scale into k discrete bins in total,  T_cont \in {[0, a_1), [a_1, a_2), ...., [a_(k-1), inf)}
# Y = T_discrete is the discrete event time:
# Y = -1 if T_cont \in (-inf, 0), Y = 0 if T_cont \in [0, a_1),  Y = 1 if T_cont in [a_1, a_2), ..., Y = k-1 if T_cont in [a_(k-1), inf)
# discrete hazards: discrete probability of h(t) = P(Y=t | Y>=t, X),  t = -1,0,1,2,...,k
# S: survival function: P(Y > t | X)
# all patients are alive from (-inf, 0) by definition, so P(Y=-1) = 0
# h(-1) = 0 ---> do not need to model
# S(-1) = P(Y > -1 | X) = 1 ----> do not need to model
'''
Summary: neural network is hazard probability function, h(t) for t = 0,1,2,...,k-1
corresponding Y = 0,1, ..., k-1. h(t) represents the probability that patient dies in [0, a_1), [a_1, a_2), ..., [a_(k-1), inf]
'''

def nll_loss(hazards, S, Y, c, alpha=0.4, eps=1e-7):
    batch_size = len(Y)
    Y = Y.view(batch_size, 1) # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float() #censorship status, 0 or 1
    if S is None:
        S = torch.cumprod(1 - hazards, dim=1) # surival is cumulative product of 1 - hazards
    # without padding, S(0) = S[0], h(0) = h[0]
    S_padded = torch.cat([torch.ones_like(c), S], 1) #S(-1) = 0, all patients are alive from (-inf, 0) by definition
    # after padding, S(0) = S[1], S(1) = S[2], etc, h(0) = h[0]
    #h[y] = h(1)
    #S[1] = S(1) 
    uncensored_loss = -(1 - c) * (torch.log(torch.gather(S_padded, 1, Y).clamp(min=eps)) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps)))
    censored_loss = - c * torch.log(torch.gather(S_padded, 1, Y+1).clamp(min=eps))
    neg_l = censored_loss + uncensored_loss
    loss = (1-alpha) * neg_l + alpha * uncensored_loss
    loss = loss.mean()
    return loss

class NLLSurvLoss(object):
    def __init__(self, alpha=0.15):
        self.alpha = alpha

    def __call__(self, hazards, S, Y, c, alpha=None):
        if alpha is None:
            return nll_loss(hazards, S, Y, c, alpha=self.alpha)
        else:
            return nll_loss(hazards, S, Y, c, alpha=alpha)

class CoxSurvLoss(object):
    def __init__(self):
        pass

    def __call__(self, hazards, S, Y, c, alpha=None):
        # This calculation credit to Travers Ching https://github.com/traversc/cox-nnet
        # Cox-nnet: An artificial neural network method for prognosis prediction of high-throughput omics data
        current_batch_len = len(S)
        R_mat = np.zeros([current_batch_len, current_batch_len], dtype=int)
        for i in range(current_batch_len):
            for j in range(current_batch_len):
                R_mat[i,j] = S[j] >= S[i]

        R_mat = torch.FloatTensor(R_mat).to(device)
        theta = hazards.reshape(-1)
        exp_theta = torch.exp(theta)
        loss_cox = -torch.mean((theta - torch.log(torch.sum(exp_theta*R_mat, dim=1))) * (1-c))
        return loss_cox


#---->metrics
from lifelines.statistics import logrank_test
import numpy as np
def cox_log_rank(hazards, labels, survtime_all):
    hazardsdata = hazards.reshape(-1)
    median = np.median(hazardsdata)
    hazards_dichotomize = np.zeros([len(hazardsdata)], dtype=int)
    hazards_dichotomize[hazardsdata < median] = 1
    survtime_all = survtime_all.reshape(-1)
    idx = hazards_dichotomize == 0
    labels = labels
    T1 = survtime_all[idx]
    T2 = survtime_all[~idx]
    E1 = labels[idx]
    E2 = labels[~idx]
    results = logrank_test(T1, T2, event_observed_A=E1, event_observed_B=E2)
    pvalue_pred = results.p_value
    return (pvalue_pred)

#---->test
import pandas as pd 
import torch
def _predictions_to_pycox(data, time_points=None):
    # predictions = {k: v['probabilities'] for k, v in data}
    predictions = {index: data[index][0] for index in range(len(data))}
    df = pd.DataFrame.from_dict(predictions)

    # Use predictions at same "time_points" for all models
    # Use MultiSurv's default output interval midpoints as default
    if time_points is None:
        time_points = np.arange(0, 4, 1)

    # Replace automatic index by time points
    df.insert(0, 'time', time_points)
    df = df.set_index('time')

    return df


#---->val loss
import torch
import torch.nn.functional as F

import torch
import torch.nn.functional as F


def cross_entropy_torch(x, y):
    # 确保 x 和 y 都是 2D 张量
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if y.dim() == 0:
        y = y.unsqueeze(0)

    # 确保 y 是长整型
    y = y.long()

    # 对整个批次应用 softmax
    x_softmax = F.softmax(x, dim=-1)

    # 获取每个样本对应的概率
    correct_probs = x_softmax[torch.arange(x.size(0)), y]

    # 计算对数并求平均
    log_probs = torch.log(correct_probs)
    loss = -torch.mean(log_probs)

    return loss


#---->Save code and config files
def save_experiment_files(cfg, config_path, model_name=None):
    """
    将当前的训练脚本、配置文件和模型文件保存到 log_path 中
    
    Args:
        cfg: 配置对象
        config_path: 配置文件路径（相对于项目根目录）
        model_name: 模型名称，用于定位模型文件
    """
    import inspect
    
    log_path = cfg.log_path
    os.makedirs(log_path, exist_ok=True)
    
    # 创建 code_backup 子目录
    code_backup_dir = os.path.join(log_path, 'code_backup')
    os.makedirs(code_backup_dir, exist_ok=True)
    
    saved_files = []
    
    # 1. 保存配置文件
    try:
        # config_path 现在应该是实际存在的完整路径
        if os.path.exists(config_path):
            dest_config = os.path.join(code_backup_dir, os.path.basename(config_path))
            shutil.copy2(config_path, dest_config)
            saved_files.append(f"Config: {os.path.basename(config_path)}")
            print(f"✓ Config file saved from: {config_path}")
        else:
            print(f"✗ Config file not found: {config_path}")
            print(f"  Current working directory: {os.getcwd()}")
            print(f"  Absolute path would be: {os.path.abspath(config_path)}")
    except Exception as e:
        print(f"✗ Warning: Failed to save config file: {e}")
        import traceback
        traceback.print_exc()
    
    # 2. 保存训练脚本 train.py
    try:
        train_script = 'train.py'
        if os.path.exists(train_script):
            dest_train = os.path.join(code_backup_dir, 'train.py')
            shutil.copy2(train_script, dest_train)
            saved_files.append("Train script: train.py")
            print(f"✓ Train script saved: train.py")
        else:
            print(f"✗ Train script not found: {train_script}")
    except Exception as e:
        print(f"✗ Warning: Failed to save train.py: {e}")
    
    # 3. 保存模型文件
    if model_name:
        try:
            # 从配置路径中提取模型路径
            # 例如: prog/BLCA/AMIL/AMIL.yaml -> models/AMIL/AMIL.py
            model_file = os.path.join('models', model_name, f'{model_name}.py')
            if os.path.exists(model_file):
                dest_model = os.path.join(code_backup_dir, f'{model_name}.py')
                shutil.copy2(model_file, dest_model)
                saved_files.append(f"Model: {model_name}.py")
                print(f"✓ Model file saved: {model_file}")
            else:
                print(f"✗ Model file not found: {model_file}")
        except Exception as e:
            print(f"✗ Warning: Failed to save model file: {e}")
    
    # 4. 保存 model_interface.py
    try:
        model_interface = 'models/model_interface.py'
        if os.path.exists(model_interface):
            dest_interface = os.path.join(code_backup_dir, 'model_interface.py')
            shutil.copy2(model_interface, dest_interface)
            saved_files.append("Model interface: model_interface.py")
            print(f"✓ Model interface saved: model_interface.py")
        else:
            print(f"✗ Model interface not found: {model_interface}")
    except Exception as e:
        print(f"✗ Warning: Failed to save model_interface.py: {e}")
    
    # 5. 保存 utils.py
    try:
        utils_file = 'utils/utils.py'
        if os.path.exists(utils_file):
            dest_utils = os.path.join(code_backup_dir, 'utils.py')
            shutil.copy2(utils_file, dest_utils)
            saved_files.append("Utils: utils.py")
            print(f"✓ Utils file saved: utils.py")
        else:
            print(f"✗ Utils file not found: {utils_file}")
    except Exception as e:
        print(f"✗ Warning: Failed to save utils.py: {e}")
    
    if saved_files:
        print("\n" + "=" * 60)
        print("✓ Saved experiment files to:", code_backup_dir)
        for file_info in saved_files:
            print(f"  - {file_info}")
        print("=" * 60 + "\n")
    
    return code_backup_dir