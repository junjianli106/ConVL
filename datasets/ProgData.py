
import h5py
import random
import torch
import pandas as pd
from pathlib import Path
import numpy as np
import torch.utils.data as data
from torch.utils.data import dataloader
from loguru import logger
import sys
import os
# 添加utils路径以便导入缓存管理器
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.shm_cache import get_cache_manager

class ProgData(data.Dataset):
    def __init__(self, dataset_cfg=None,
                 state=None):
        # Set all input args as attributes
        self.__dict__.update(locals())
        self.dataset_cfg = dataset_cfg

        #---->data和label
        self.nfolds = self.dataset_cfg.nfold
        self.fold = self.dataset_cfg.fold
        self.feature_high_path = self.dataset_cfg.data_high_dir
        self.csv_dir = self.dataset_cfg.label_dir + f'fold{self.fold}.csv'
        self.slide_data = pd.read_csv(self.csv_dir, index_col=0)
        
        #---->初始化缓存管理器
        self.cache_manager = get_cache_manager(enable_cache=getattr(self.dataset_cfg, 'enable_shm_cache', True))
        # 从配置中获取数据集名称（优先使用train.py中设置的dataset_name_for_cache）
        self.dataset_name = getattr(self.dataset_cfg, 'dataset_name_for_cache', None)
        # 获取特征提取器名称（如果单独存储）
        self.feature_extractor = getattr(self.dataset_cfg, 'feature_extractor', None)
        if self.dataset_name is None:
            # 尝试从配置的dataset_name获取
            self.dataset_name = getattr(self.dataset_cfg, 'dataset_name', None)
        if self.dataset_name is None:
            # 尝试从路径中提取数据集名称
            label_dir = str(self.dataset_cfg.label_dir)
            if 'BLCA' in label_dir:
                self.dataset_name = 'BLCA'
            else:
                self.dataset_name = 'UNKNOWN'

        #---->order
        self.shuffle = self.dataset_cfg.data_shuffle

        #---->
        if state == 'train':
            self.data = self.slide_data['train_slide_id'].dropna().reset_index(drop=True)
            self.survival_months = self.slide_data['train_survival_months'].dropna().reset_index(drop=True)
            self.censorship = self.slide_data['train_censorship'].dropna().reset_index(drop=True)
            self.case_id = self.slide_data['train_case_id'].dropna().reset_index(drop=True)
            self.label = self.slide_data['train_disc_label'].dropna().reset_index(drop=True)
        if state == 'val':
            self.data = self.slide_data['val_slide_id'].dropna().reset_index(drop=True)
            self.survival_months = self.slide_data['val_survival_months'].dropna().reset_index(drop=True)
            self.censorship = self.slide_data['val_censorship'].dropna().reset_index(drop=True)
            self.case_id = self.slide_data['val_case_id'].dropna().reset_index(drop=True)
            self.label = self.slide_data['val_disc_label'].dropna().reset_index(drop=True)
        if state == 'test':
            self.data = self.slide_data['test_slide_id'].dropna().reset_index(drop=True)
            self.survival_months = self.slide_data['test_survival_months'].dropna().reset_index(drop=True)
            self.censorship = self.slide_data['test_censorship'].dropna().reset_index(drop=True)
            self.case_id = self.slide_data['test_case_id'].dropna().reset_index(drop=True)
            self.label = self.slide_data['test_disc_label'].dropna().reset_index(drop=True)
            self.label = self.slide_data['test_disc_label'].dropna().reset_index(drop=True)

        # #---->Concat related information together
        splits = [self.data, self.survival_months, self.censorship, self.case_id, self.label]
        self.split_data = pd.concat(splits, ignore_index = True, axis=1)
        self.split_data.columns = ['slide_id', 'survival_months', 'censorship', 'case_id', 'disc_label']

        #---->get patient data
        self.patient_df = self.split_data.drop_duplicates(['case_id']).copy()
        self.patient_df.set_index(keys='case_id', drop=True, inplace=True)
        self.split_data.set_index(keys='case_id', drop=True, inplace=True)

        #---->Establish a connection between patient_df and data
        self.patient_dict = {}
        for patient in self.patient_df.index:
            slide_ids = self.split_data.loc[patient, 'slide_id'] #取出case_id
            if isinstance(slide_ids, str):
                slide_ids = np.array(slide_ids).reshape(-1)
            else:
                slide_ids = slide_ids.values
            self.patient_dict.update({patient:slide_ids}) #更新字典，每个patient包括哪些Slide
        

    def __len__(self):
        return len(self.patient_df)

    def _normalize_coordinates(self, coords):
        # 选取坐标x和y的最大值，进行minmax归一化
        max_vals = np.max(coords, axis=0)
        min_vals = np.min(coords, axis=0)

        # 使用NumPy数组进行计算，而不是列表
        ranges = max_vals - min_vals

        # 加上一个很小的数防止除以零
        norm_coords = (coords - min_vals) / (ranges + 1e-8)
        return norm_coords

    def __getitem__(self, idx):
        case_id = self.case_id[idx]
        event_time = self.survival_months[idx]
        censorship = self.censorship[idx]
        label = int(self.label[idx])
        slide_ids = self.patient_dict[case_id]

        #---->Load all WSI data under a patient
        features = []
        for slide_id in slide_ids:
            # 使用缓存管理器获取实际路径（优先从/dev/shm读取）
            original_path = Path(self.feature_high_path) / f'{slide_id}.h5'
            if self.cache_manager and self.dataset_name:
                # 如果dataset_name已包含特征提取器名称，get_feature_path会自动识别
                # 否则传递单独的feature_extractor参数
                actual_path = self.cache_manager.get_feature_path(
                    str(slide_id), self.dataset_name, original_path, self.feature_extractor
                )
            else:
                actual_path = original_path
            
            with h5py.File(actual_path, 'r') as f:
                loaded_features = f['features'][:]
            # Convert numpy array to torch tensor
            loaded_features = torch.from_numpy(loaded_features).float()
            features.append(loaded_features)
        features = torch.cat(features, dim=0)

        return features,  label, event_time, censorship