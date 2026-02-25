'''
python train.py --stage='train' --config="prog/BLCA/AMIL/AMIL.yaml" --gpus=0 --fold=0 --seed=0 --n_shot=1 --feature_extractor=conch
'''
import os
import time
import argparse
from pathlib import Path
import numpy as np
import glob
import pytorch_lightning as pl
from pytorch_lightning import Trainer
import setproctitle

from datasets import DataInterface
from models import ModelInterfaceProg
from glob import glob
from utils.utils import read_yaml, load_loggers, load_callbacks, save_experiment_files
from utils.shm_cache import get_cache_manager
from pathlib import Path




def parse_arguments():
    parser = argparse.ArgumentParser()

    # Basic configuration parameters
    parser.add_argument('--log_path',  default='./logs/', type=str, help='Base log path (will be suffixed with feature extractor name)')
    parser.add_argument('--feature_extractor', default='conch', type=str, help='Feature extractor name (e.g., conch, uni, resnet50)')
    parser.add_argument('--config', default='', type=str, help='Path to configuration file')
    parser.add_argument('--stage', default='train', type=str, help='Stage: train or test')

    # Training control parameters
    parser.add_argument('--seed', default=0, type=int, help='Random seed for reproducibility')
    parser.add_argument('--epochs', default=200, type=int, help='Number of training epochs')
    parser.add_argument('--patience', default=8, type=int, help='Patience for early stopping')

    # Text info
    parser.add_argument('--text_prompt_path', default='./text_prompt', type=str, help='Path to text prompt file')
    parser.add_argument('--llm_model', default='Gemini_25_flash', type=str, help='Gemini_2_flash')

    # Data-related parameters
    parser.add_argument('--fold', default=2, type=int, help='Cross-validation fold number')
    parser.add_argument('--is_few_shot', action='store_true', help='Enable few-shot learning')
    parser.add_argument('--n_shot', default=1, type=int, help='Number of samples per class (for few-shot learning)')

    # Hardware and performance parameters
    parser.add_argument('--gpus', default=[0], help='GPU indices to use')
    parser.add_argument('--grad_acc', default=2, type=int, help='Gradient accumulation steps')

    #
    parser.add_argument('--concept_weight', default=0.5, type=float,)
    parser.add_argument('--w_er', default=0.5, type=float,)
    parser.add_argument('--w_clst', default=-0.5, type=float,)
    parser.add_argument('--w_concept_clst', default=-0.2, type=float,)
    parser.add_argument('--use_instance_prompt', action='store_true', help='Enable instance prompt')
    parser.add_argument('--use_cross_attn', action='store_true', help='Enable cross attention')
    parser.add_argument('--use_ot_loss', action='store_true', help='Enable optimal transport loss')
    
    # Negative Prompt Filter parameters
    parser.add_argument('--use_neg_filter', action='store_true', help='Enable negative prompt filter')
    parser.add_argument('--neg_filter_mode', default='both', type=str, choices=['soft', 'hard', 'both'],
                        help='Negative filter mode: soft, hard, or both')
    parser.add_argument('--neg_quantile', default=0.90, type=float, help='Quantile threshold for negative filtering')
    parser.add_argument('--neg_min_keep', default=64, type=int, help='Minimum number of tokens to keep after filtering')
    parser.add_argument("--log_suffix", action='store_true')

    return parser.parse_args()

def initialize_trainer(cfg):
    return Trainer(
        num_sanity_val_steps=0,
        logger=cfg.load_loggers,
        callbacks=cfg.callbacks,
        max_epochs=cfg.General.epochs,
        devices=[int(cfg.General.gpus)],
        accelerator="gpu",
        precision=cfg.General.precision,
        accumulate_grad_batches=cfg.General.grad_acc,
        check_val_every_n_epoch=1,
    )

def load_data_interface(cfg):
    return DataInterface(
        train_batch_size=cfg.Data.train_dataloader.batch_size,
        train_num_workers=cfg.Data.train_dataloader.num_workers,
        test_batch_size=cfg.Data.test_dataloader.batch_size,
        test_num_workers=cfg.Data.test_dataloader.num_workers,
        dataset_name=cfg.Data.dataset_name,
        dataset_cfg=cfg.Data,
    )

def load_model_interface(cfg):
    model_params = {
        'model': cfg.Model,
        'loss': cfg.Loss,
        'optimizer': cfg.Optimizer,
        'data': cfg.Data,
        'log': cfg.log_path
    }
    return ModelInterfaceProg(**model_params)


def main(cfg):
    # Set random seed for reproducibility
    pl.seed_everything(cfg.Data.sampling_seed)

    # Initialize logging and callbacks
    cfg.load_loggers = load_loggers(cfg, use_suffix=cfg.General.log_suffix)

        # Early check for existing test results to avoid slow model loading
    test_metrics_path = os.path.join(cfg.log_path, "test_metrics.csv")
    test_survival_metrics_path = os.path.join(cfg.log_path, "result.csv")
    
    if os.path.exists(test_metrics_path) or os.path.exists(test_survival_metrics_path):
        print(f"Skipping training because test results already exist in {cfg.log_path}.")
        if os.path.exists(test_metrics_path):
            print(f"  Found: {test_metrics_path}")
        if os.path.exists(test_survival_metrics_path):
            print(f"  Found: {test_survival_metrics_path}")
        return  # Exit early to avoid slow model/data loading


    cfg.callbacks = load_callbacks(cfg)
    
    # Save experiment files (config, train.py, model files) to log_path
    model_name = cfg.Model.name if hasattr(cfg.Model, 'name') else None
    # 使用实际的配置文件路径
    actual_path = cfg.actual_config_path if hasattr(cfg, 'actual_config_path') else cfg.config
    save_experiment_files(cfg, actual_path, model_name)

    # Initialize data module and trainer
    dm = load_data_interface(cfg)
    trainer = initialize_trainer(cfg)

    if cfg.General.server == 'train':
        # Training mode
        # Check if test_metrics.csv already exists
        model = load_model_interface(cfg)
        trainer.fit(model=model, datamodule=dm)
    else:
        # Testing mode - Load checkpoints and evaluate
        # Find all checkpoint files
        model_paths = [str(path) for path in glob(f'{cfg.log_path}/*.ckpt') if 'epoch' in str(path)]
        # Test each checkpoint
        for path in model_paths:
            print("\n" + "=" * 50)
            print(f"Testing checkpoint: {os.path.basename(path)}")
            print("=" * 50)

            # Check if test_metrics.csv exists in the log_path
            if os.path.exists(test_metrics_path):
                print(f"Skipping testing for {os.path.basename(path)} because {test_metrics_path} already exists.")
                continue  # Skip to the next checkpoint

            # Load model from checkpoint and test
            new_model = ModelInterfaceProg.load_from_checkpoint(checkpoint_path=path, cfg=cfg, map_location='cpu')
            trainer.test(model=new_model, datamodule=dm)
    
    # 训练/测试完成后，标记缓存状态
    if enable_shm_cache and cfg.General.server == 'train':
        try:
            cache_manager = get_cache_manager(enable_cache=True)
            dataset_name_for_cache = getattr(cfg.Data, 'dataset_name_for_cache', None)
            feature_extractor = getattr(cfg.Data, 'feature_extractor', None)
            if dataset_name_for_cache:
                if '_' in dataset_name_for_cache:
                    parts = dataset_name_for_cache.rsplit('_', 1)
                    if len(parts) == 2:
                        dataset_name = parts[0]
                        if not feature_extractor:
                            feature_extractor = parts[1]
                    else:
                        dataset_name = dataset_name_for_cache
                else:
                    dataset_name = dataset_name_for_cache
                cache_manager.finalize_dataset_cache(dataset_name, feature_extractor)
        except Exception as e:
            print(f"Warning: 更新缓存状态失败: {e}")


if __name__ == '__main__':
    start_ts = time.time()
    
    args = parse_arguments()
    dataset_name = args.config.split('/')[2]
    model_name = args.config.split('/')[3]

    print("\n\n\n" + "=" * 60)
    print(f"Dataset name: {dataset_name}")
    print("=" * 60)

    # 读取配置文件 - 尝试多个可能的路径
    config_paths_to_try = [
        args.config,
        os.path.join('configs', args.config),
        os.path.join('configs', args.config),
    ]
    
    actual_config_path = None
    for config_path in config_paths_to_try:
        if os.path.exists(config_path):
            actual_config_path = config_path
            cfg = read_yaml(config_path)
            print(f"✓ Config loaded from: {config_path}")
            break
    
    if actual_config_path is None:
        raise FileNotFoundError(f"Config file not found. Tried: {config_paths_to_try}")

    # Set basic configuration parameters (prog task only)
    cfg.task = 'prog'
    cfg.config = args.config
    cfg.actual_config_path = actual_config_path  # 保存实际路径供后续使用
    cfg.General.server = args.stage
    
    # 添加特征提取网络后缀到 log_path
    cfg.General.log_path = args.log_path.rstrip('/') + '_' + args.feature_extractor + '/'

    # Set model configuration parameters
    cfg.Model.use_instance_prompt = args.use_instance_prompt
    cfg.Model.use_cross_attn = args.use_cross_attn
    cfg.Model.use_ot_loss = args.use_ot_loss

    # Set log suffix configuration
    cfg.General.log_suffix = args.log_suffix if hasattr(args, 'log_suffix') else False

    # Set training parameters
    cfg.General.seed = args.seed
    cfg.General.grad_acc = args.grad_acc
    cfg.General.epochs = args.epochs
    cfg.General.patience = args.patience
    cfg.General.gpus = args.gpus

    # Set data parameters
    cfg.Data.fold = args.fold
    cfg.Data.sampling_seed = args.seed
    cfg.Data.is_few_shot = args.is_few_shot
    cfg.Data.n_shot = args.n_shot

    args.llm_model = cfg.Model.encoder if cfg.Model.encoder else args.llm_model

    # 初始化 /dev/shm 缓存（如果启用）
    enable_shm_cache = getattr(cfg.Data, 'enable_shm_cache', True)
    if enable_shm_cache and cfg.General.server == 'train':
        try:
            cache_manager = get_cache_manager(enable_cache=True)
            # 获取数据集配置
            data_high_dir = Path(cfg.Data.data_high_dir)
            label_dir = Path(cfg.Data.label_dir)
            nfolds = getattr(cfg.Data, 'nfold', 4)
            
            # 初始化缓存（包含特征提取器名称以区分不同维度的特征）
            cache_info = cache_manager.initialize_dataset_cache(
                dataset_name=dataset_name,
                data_dir=data_high_dir,
                label_dir=label_dir,
                nfolds=nfolds,
                feature_extractor=args.feature_extractor
            )
            
            # 将缓存信息保存到配置中
            cfg.Data.enable_shm_cache = True
            cfg.Data.cache_info = cache_info
            # 保存包含特征提取器的数据集名称供数据加载类使用
            cfg.Data.dataset_name_for_cache = f"{dataset_name}_{args.feature_extractor}"
            cfg.Data.feature_extractor = args.feature_extractor  # 单独保存特征提取器名称
            
            print(f"缓存初始化完成: {cache_info}")
        except Exception as e:
            print(f"Warning: 缓存初始化失败，将使用原始路径: {e}")
            import traceback
            traceback.print_exc()
            cfg.Data.enable_shm_cache = False
    else:
        cfg.Data.enable_shm_cache = False

    main(cfg)
    end_ts = time.time()

    elapsed_seconds = end_ts - start_ts

    minutes = int(elapsed_seconds // 60)
    seconds = elapsed_seconds % 60

    print(f"main 函数执行完毕，总耗时: {minutes} 分 {seconds:.2f} 秒")