#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
/dev/shm 缓存管理模块
实现按需分配 + 优先级的缓存策略，支持多数据集并发训练
"""

import os
import json
import shutil
import time
import fcntl
import psutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import h5py


class SHMCacheManager:
    """共享内存缓存管理器"""
    
    CACHE_BASE_DIR = Path('/dev/shm/dataset_cache')
    METADATA_FILE = CACHE_BASE_DIR / '.cache_metadata.json'
    LOCK_FILE = CACHE_BASE_DIR / '.lock'
    MAX_CAPACITY_GB = 120.0 -10
    CLEANUP_THRESHOLD_GB = 110.0-10
    WARNING_THRESHOLD_GB = 115.0-10
    
    def __init__(self, enable_cache: bool = True):
        """
        初始化缓存管理器
        
        Args:
            enable_cache: 是否启用缓存（默认True）
        """
        self.enable_cache = enable_cache
        if not self.enable_cache:
            return
        
        # 创建缓存目录
        self.CACHE_BASE_DIR.mkdir(parents=True, exist_ok=True)
        
        # 初始化元数据文件
        if not self.METADATA_FILE.exists():
            self._init_metadata()
    
    def _init_metadata(self):
        """初始化元数据文件"""
        metadata = {
            'total_size_gb': 0.0,
            'cleanup_threshold_gb': self.CLEANUP_THRESHOLD_GB,
            'max_capacity_gb': self.MAX_CAPACITY_GB,
            'datasets': {}
        }
        self._save_metadata(metadata)
    
    def _load_metadata(self) -> Dict:
        """加载元数据"""
        if not self.METADATA_FILE.exists():
            self._init_metadata()
        
        try:
            with open(self.METADATA_FILE, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            # 如果文件损坏，重新初始化
            self._init_metadata()
            return self._load_metadata()
    
    def _save_metadata(self, metadata: Dict):
        """保存元数据"""
        with open(self.METADATA_FILE, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def _acquire_lock(self, timeout: int = 60):
        """获取文件锁"""
        lock_fd = open(self.LOCK_FILE, 'w')
        try:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock_fd
        except IOError:
            # 如果无法立即获取锁，等待
            import time
            start_time = time.time()
            while time.time() - start_time < timeout:
                try:
                    fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return lock_fd
                except IOError:
                    time.sleep(0.1)
            raise TimeoutError(f"无法在 {timeout} 秒内获取锁")
    
    def _release_lock(self, lock_fd):
        """释放文件锁"""
        if lock_fd:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
            lock_fd.close()
    
    def _get_file_size_gb(self, file_path: Path) -> float:
        """获取文件大小（GB）"""
        if file_path.exists():
            return file_path.stat().st_size / (1024 ** 3)
        return 0.0
    
    def _estimate_dataset_size(self, dataset_name: str, data_dir: Path, 
                                fold_csv_paths: List[Path]) -> float:
        """
        估算数据集大小
        
        Args:
            dataset_name: 数据集名称
            data_dir: 数据目录
            fold_csv_paths: fold CSV文件路径列表
        
        Returns:
            估算的大小（GB）
        """
        import pandas as pd
        
        slide_ids = set()
        for csv_path in fold_csv_paths:
            if not csv_path.exists():
                continue
            try:
                df = pd.read_csv(csv_path)
                # 收集所有slide_id
                for col in ['train_slide_id', 'val_slide_id', 'test_slide_id']:
                    if col in df.columns:
                        slide_ids.update(df[col].dropna().astype(str).tolist())
            except Exception as e:
                print(f"Warning: 无法读取 {csv_path}: {e}")
        
        # 估算总大小（采样几个文件取平均值）
        total_size = 0.0
        sample_count = min(10, len(slide_ids))
        if sample_count == 0:
            return 0.0
        
        sample_slides = list(slide_ids)[:sample_count]
        for slide_id in sample_slides:
            h5_path = data_dir / f'{slide_id}.h5'
            if h5_path.exists():
                total_size += self._get_file_size_gb(h5_path)
        
        if sample_count > 0:
            avg_size = total_size / sample_count
            estimated_size = avg_size * len(slide_ids)
            return estimated_size
        
        return 0.0
    
    def _cleanup_datasets(self, metadata: Dict, target_free_gb: float) -> float:
        """
        清理数据集缓存
        
        Args:
            metadata: 元数据
            target_free_gb: 目标释放的空间（GB）
        
        Returns:
            实际释放的空间（GB）
        """
        # 检查进程状态
        self._check_process_status(metadata)
        
        # 收集清理候选
        cleanup_candidates = []
        for dataset, info in metadata['datasets'].items():
            # 跳过正在训练的数据集
            if info.get('status') == 'training':
                # 检查进程是否还在运行
                pid = info.get('pid')
                if pid and self._is_process_running(pid):
                    continue
            
            # 计算清理优先级
            priority = self._calculate_cleanup_priority(info)
            cleanup_candidates.append((priority, dataset, info))
        
        # 按优先级排序
        cleanup_candidates.sort(key=lambda x: x[0])
        
        # 清理直到达到目标空间
        freed_space = 0.0
        cleaned_datasets = []
        
        for priority, dataset, info in cleanup_candidates:
            if freed_space >= target_free_gb:
                break
            
            # 执行清理
            dataset_cache_dir = self.CACHE_BASE_DIR / dataset
            if dataset_cache_dir.exists():
                try:
                    shutil.rmtree(dataset_cache_dir)
                    freed_space += info.get('size_gb', 0.0)
                    cleaned_datasets.append(dataset)
                    print(f"清理缓存: {dataset} ({info.get('size_gb', 0.0):.2f} GB)")
                except Exception as e:
                    print(f"Warning: 清理 {dataset} 失败: {e}")
            
            # 更新元数据
            metadata['total_size_gb'] -= info.get('size_gb', 0.0)
            del metadata['datasets'][dataset]
        
        if cleaned_datasets:
            print(f"清理完成: 释放 {freed_space:.2f} GB, 清理了 {len(cleaned_datasets)} 个数据集")
        
        return freed_space
    
    def _calculate_cleanup_priority(self, info: Dict) -> float:
        """计算清理优先级，返回值越小优先级越高"""
        # 优先级1：已完成训练
        if info.get('status') == 'completed':
            base_priority = 1.0
        # 优先级2：空闲状态（进程已退出）
        elif info.get('status') == 'idle':
            base_priority = 2.0
        # 优先级3：正在训练（几乎不清理）
        else:
            base_priority = 100.0
        
        # 在相同状态内，按最后访问时间排序
        last_access = info.get('last_access', '')
        if last_access:
            try:
                last_time = datetime.fromisoformat(last_access)
                time_factor = (datetime.now() - last_time).total_seconds() / 3600  # 转换为小时
            except:
                time_factor = 0.0
        else:
            time_factor = 0.0
        
        return base_priority + time_factor * 0.01
    
    def _check_process_status(self, metadata: Dict):
        """检查进程状态，更新元数据"""
        for dataset, info in list(metadata['datasets'].items()):
            pid = info.get('pid')
            if pid and info.get('status') == 'training':
                if not self._is_process_running(pid):
                    # 进程已退出，标记为idle
                    info['status'] = 'idle'
                    print(f"检测到进程已退出: {dataset} (PID: {pid})")
    
    def _is_process_running(self, pid: int) -> bool:
        """检查进程是否在运行"""
        try:
            return psutil.pid_exists(pid)
        except:
            return False
    
    def initialize_dataset_cache(self, dataset_name: str, data_dir: Path, 
                                  label_dir: Path, nfolds: int = 4, 
                                  feature_extractor: Optional[str] = None) -> Dict:
        """
        初始化数据集缓存
        
        Args:
            dataset_name: 数据集名称（如 'BLCA'）
            data_dir: 特征文件目录
            label_dir: 标签文件目录
            nfolds: fold数量
            feature_extractor: 特征提取器名称（如 'conch', 'uni', 'titan'），用于区分不同维度的特征
        
        Returns:
            缓存配置信息
        """
        if not self.enable_cache:
            return {'strategy': 'disabled', 'cache_dir': None}
        
        # 构建包含特征提取器的缓存键名
        if feature_extractor:
            cache_key = f"{dataset_name}_{feature_extractor}"
        else:
            cache_key = dataset_name
        
        lock_fd = None
        try:
            # 获取锁
            lock_fd = self._acquire_lock()
            
            # 加载元数据
            metadata = self._load_metadata()
            
            # 检查数据集是否已缓存
            if cache_key in metadata['datasets']:
                info = metadata['datasets'][cache_key]
                if info.get('status') == 'training' and self._is_process_running(info.get('pid')):
                    print(f"数据集 {cache_key} 已在缓存中（由进程 {info.get('pid')} 使用）")
                    return {
                        'strategy': info.get('strategy', 'full'),
                        'cache_dir': str(self.CACHE_BASE_DIR / cache_key),
                        'cached_splits': info.get('cached_splits', ['train', 'val', 'test'])
                    }
            
            # 收集所有fold的CSV文件
            fold_csv_paths = []
            for fold in range(nfolds):
                csv_path = Path(label_dir) / f'fold{fold}.csv'
                if csv_path.exists():
                    fold_csv_paths.append(csv_path)
            
            # 估算数据集大小
            dataset_size = self._estimate_dataset_size(dataset_name, data_dir, fold_csv_paths)
            print(f"数据集 {cache_key} 估算大小: {dataset_size:.2f} GB")
            
            # 检查容量
            current_used = metadata['total_size_gb']
            available = self.MAX_CAPACITY_GB - current_used
            
            # 如果容量不足，触发清理
            if current_used > self.CLEANUP_THRESHOLD_GB:
                target_free = dataset_size + 10.0
                self._cleanup_datasets(metadata, target_free)
                available = self.MAX_CAPACITY_GB - metadata['total_size_gb']
            
            # 决定缓存策略
            if dataset_size <= available:
                strategy = 'full'
                cached_splits = ['train', 'val', 'test']
                cache_size = dataset_size
            elif dataset_size * 0.7 <= available:
                strategy = 'partial_split'
                cached_splits = ['train', 'val']
                cache_size = dataset_size * 0.7
            elif dataset_size * 0.5 <= available:
                strategy = 'partial_split'
                cached_splits = ['train']
                cache_size = dataset_size * 0.5
            else:
                # 空间严重不足，尝试清理更多空间
                target_free = dataset_size + 10.0
                freed = self._cleanup_datasets(metadata, target_free)
                available = self.MAX_CAPACITY_GB - metadata['total_size_gb']
                
                if dataset_size <= available:
                    strategy = 'full'
                    cached_splits = ['train', 'val', 'test']
                    cache_size = dataset_size
                else:
                    strategy = 'partial_split'
                    cached_splits = ['train']
                    cache_size = min(available * 0.9, dataset_size * 0.5)
                    print(f"Warning: {cache_key} 只能部分缓存 ({cache_size:.2f} GB)")
            
            # 执行缓存
            cache_dir = self.CACHE_BASE_DIR / cache_key
            cache_dir.mkdir(parents=True, exist_ok=True)
            
            actual_size = self._cache_dataset_files(
                dataset_name, data_dir, label_dir, fold_csv_paths, 
                cache_dir, cached_splits
            )
            
            # 更新元数据
            metadata['datasets'][cache_key] = {
                'size_gb': actual_size,
                'file_count': len(list(cache_dir.glob('*.h5'))),
                'cached_splits': cached_splits,
                'strategy': strategy,
                'status': 'training',
                'pid': os.getpid(),
                'start_time': datetime.now().isoformat(),
                'last_access': datetime.now().isoformat()
            }
            metadata['total_size_gb'] = sum(
                info['size_gb'] for info in metadata['datasets'].values()
            )
            
            self._save_metadata(metadata)
            
            print(f"数据集 {cache_key} 缓存完成: {actual_size:.2f} GB, 策略: {strategy}")
            
            return {
                'strategy': strategy,
                'cache_dir': str(cache_dir),
                'cached_splits': cached_splits
            }
            
        except Exception as e:
            print(f"Error: 初始化缓存失败: {e}")
            import traceback
            traceback.print_exc()
            return {'strategy': 'failed', 'cache_dir': None}
        finally:
            if lock_fd:
                self._release_lock(lock_fd)
    
    def _cache_dataset_files(self, dataset_name: str, data_dir: Path, 
                             label_dir: Path, fold_csv_paths: List[Path],
                             cache_dir: Path, cached_splits: List[str]) -> float:
        """
        缓存数据集文件
        
        Returns:
            实际缓存的大小（GB）
        """
        import pandas as pd
        
        # 收集需要缓存的slide_id（去重）
        slide_ids = set()
        for csv_path in fold_csv_paths:
            try:
                df = pd.read_csv(csv_path)
                for split in cached_splits:
                    col = f'{split}_slide_id'
                    if col in df.columns:
                        slide_ids.update(df[col].dropna().astype(str).tolist())
            except Exception as e:
                print(f"Warning: 无法读取 {csv_path}: {e}")
        
        # 复制文件到缓存目录
        total_size = 0.0
        cached_count = 0
        failed_count = 0
        
        print(f"开始缓存 {len(slide_ids)} 个文件到 {cache_dir}...")
        
        for idx, slide_id in enumerate(slide_ids):
            if (idx + 1) % 100 == 0:
                print(f"  进度: {idx + 1}/{len(slide_ids)} ({cached_count} 成功, {failed_count} 失败)")
            
            src_path = data_dir / f'{slide_id}.h5'
            dst_path = cache_dir / f'{slide_id}.h5'
            
            # 如果目标文件已存在，跳过
            if dst_path.exists():
                total_size += self._get_file_size_gb(dst_path)
                cached_count += 1
                continue
            
            if src_path.exists():
                try:
                    # 使用硬链接（如果可能）或复制
                    try:
                        os.link(src_path, dst_path)
                    except OSError:
                        # 如果硬链接失败（跨文件系统），使用复制
                        shutil.copy2(src_path, dst_path)
                    
                    total_size += self._get_file_size_gb(dst_path)
                    cached_count += 1
                except Exception as e:
                    print(f"Warning: 无法缓存 {slide_id}: {e}")
                    failed_count += 1
            else:
                failed_count += 1
        
        print(f"缓存完成: {cached_count} 成功, {failed_count} 失败, 总大小: {total_size:.2f} GB")
        return total_size
    
    def get_feature_path(self, slide_id: str, dataset_name: str, 
                        original_path: Path, feature_extractor: Optional[str] = None) -> Path:
        """
        获取特征文件路径（优先从缓存读取）
        
        Args:
            slide_id: slide ID
            dataset_name: 数据集名称（可能已包含特征提取器名称，格式为 'dataset_name' 或 'dataset_name_feature_extractor'）
            original_path: 原始路径
            feature_extractor: 特征提取器名称（可选，如果dataset_name未包含则使用此参数）
        
        Returns:
            实际使用的路径（缓存路径或原始路径）
        """
        if not self.enable_cache:
            return original_path
        
        # 构建缓存键名：如果dataset_name已包含特征提取器，直接使用；否则组合
        if '_' in dataset_name and any(ext in dataset_name for ext in ['conch', 'uni', 'titan', 'univ2']):
            # dataset_name已经包含特征提取器名称
            cache_key = dataset_name
        elif feature_extractor:
            cache_key = f"{dataset_name}_{feature_extractor}"
        else:
            cache_key = dataset_name
        
        cache_path = self.CACHE_BASE_DIR / cache_key / f'{slide_id}.h5'
        
        if cache_path.exists():
            # 更新最后访问时间
            self._update_last_access(cache_key)
            return cache_path
        else:
            # 缓存未命中，使用原始路径
            return original_path
    
    def _update_last_access(self, cache_key: str):
        """更新最后访问时间（异步，不阻塞）"""
        try:
            lock_fd = self._acquire_lock(timeout=5)
            try:
                metadata = self._load_metadata()
                if cache_key in metadata['datasets']:
                    metadata['datasets'][cache_key]['last_access'] = datetime.now().isoformat()
                    self._save_metadata(metadata)
            finally:
                self._release_lock(lock_fd)
        except:
            pass  # 忽略更新失败，不影响训练
    
    def finalize_dataset_cache(self, dataset_name: str, feature_extractor: Optional[str] = None):
        """
        标记数据集训练完成
        
        Args:
            dataset_name: 数据集名称
            feature_extractor: 特征提取器名称（可选）
        """
        if not self.enable_cache:
            return
        
        # 构建缓存键名
        if feature_extractor:
            cache_key = f"{dataset_name}_{feature_extractor}"
        else:
            cache_key = dataset_name
        
        lock_fd = None
        try:
            lock_fd = self._acquire_lock()
            metadata = self._load_metadata()
            
            if cache_key in metadata['datasets']:
                metadata['datasets'][cache_key]['status'] = 'completed'
                metadata['datasets'][cache_key]['completion_time'] = datetime.now().isoformat()
                self._save_metadata(metadata)
                print(f"数据集 {cache_key} 训练完成，标记为 completed")
        except Exception as e:
            print(f"Warning: 更新缓存状态失败: {e}")
        finally:
            if lock_fd:
                self._release_lock(lock_fd)


# 全局缓存管理器实例
_cache_manager = None

def get_cache_manager(enable_cache: bool = True) -> SHMCacheManager:
    """获取全局缓存管理器实例"""
    global _cache_manager
    if _cache_manager is None:
        _cache_manager = SHMCacheManager(enable_cache=enable_cache)
    return _cache_manager

