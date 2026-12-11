"""Standalone FSF with the corrected 50/90 schedule."""

crop_size = (256, 256)

custom_hooks = [{'type': 'ProgressHook'},
 {'min_delta': 0.0, 'min_stop_epoch': 120, 'patience': 5, 'type': 'AnyIoUEarlyStoppingHook'},
 {'type': 'DynamicSCNPRecordHook'}]

custom_imports = {'allow_failed_imports': False,
 'imports': ['r0_hooks',
             'data.paired_transforms',
             'data.cloud_shadow_aug',
             'modules.backbones.rvsa_multicontext',
             'modules.segmentors.multiscale_edl',
             'modules.necks.rvsa_sdm_fsf',
             'modules.decode_heads.reedl_unet',
             'modules.losses.fit_first_reedl',
             'modules.hooks.unique_iou_checkpoint',
             'modules.hooks.any_iou_early_stop',
             'modules.hooks.dynamic_scnp_record']}

data_preprocessor = {'bgr_to_rgb': True,
 'mean': [123.675, 116.28, 103.53, 123.675, 116.28, 103.53],
 'pad_val': 0,
 'seg_pad_val': 255,
 'size_divisor': 32,
 'std': [58.395, 57.12, 57.375, 58.395, 57.12, 57.375],
 'test_cfg': {'size_divisor': 32},
 'type': 'DualInputSegDataPreProcessor'}

data_root = 'datasets/ht_illegal'

dataset_type = 'HTChangeSynthetic_Dataset'

default_hooks = {'checkpoint': {'by_epoch': True,
                'interval': 1,
                'max_keep_ckpts': 3,
                'rule': 'greater',
                'save_best': ['mIoU', 'changed_image_IoU', 'changed_pixel_IoU'],
                'type': 'UniqueIoUCheckpointHook'},
 'logger': {'interval': 5, 'log_metric_by_epoch': True, 'type': 'LoggerHook'},
 'param_scheduler': {'type': 'ParamSchedulerHook'},
 'sampler_seed': {'type': 'DistSamplerSeedHook'},
 'timer': {'type': 'IterTimerHook'},
 'visualization': {'img_shape': (256, 256, 3), 'interval': 1, 'type': 'CDVisualizationHook'}}

default_scope = 'opencd'

env_cfg = {'cudnn_benchmark': True,
 'dist_cfg': {'backend': 'nccl'},
 'mp_cfg': {'mp_start_method': 'fork', 'opencv_num_threads': 0}}

launcher = 'pytorch'

load_from = None

log_level = 'INFO'

log_processor = {'by_epoch': True, 'type': 'LogProcessor', 'window_size': 50}

model = {'backbone': {'adapter_hidden': 64,
              'adapter_indices': (3, 7),
              'attn_drop_rate': 0.0,
              'depth': 12,
              'drop_path_rate': 0.3,
              'drop_rate': 0.0,
              'embed_dim': 768,
              'frozen_stages': -1,
              'img_size': 256,
              'mlp_ratio': 4,
              'num_heads': 12,
              'out_indices': [3, 5, 7, 11],
              'patch_size': 16,
              'pretrained': 'weights/last_vit_b_rvsa_ss_is_rd_pretrn_model_encoder.pth',
              'qk_scale': None,
              'qkv_bias': True,
              'type': 'RVSA_MultiContext',
              'use_abs_pos_emb': True,
              'use_checkpoint': False},
 'data_preprocessor': {'bgr_to_rgb': True,
                       'mean': [123.675, 116.28, 103.53, 123.675, 116.28, 103.53],
                       'pad_val': 0,
                       'seg_pad_val': 255,
                       'size_divisor': 32,
                       'std': [58.395, 57.12, 57.375, 58.395, 57.12, 57.375],
                       'test_cfg': {'size_divisor': 32},
                       'type': 'DualInputSegDataPreProcessor'},
 'decode_head': {'align_corners': False,
                 'attention_type': None,
                 'center': False,
                 'channels': 64,
                 'decoder_channels': (512, 256, 128, 64),
                 'dropout_ratio': 0.1,
                 'ignore_index': 255,
                 'in_channels': (192, 128, 64, 32),
                 'in_index': (0, 1, 2, 3),
                 'loss_decode': {
                                 'early_region_grad_limit': 0.9,
                                 'foreground_fit_weight': 3.0,
                                 'foreground_gradient_focus': 4.0,
                                 'gradient_probe_interval': 50,
                                 'ignore_index': 255,
                                 'pixel_grad_budget': 0.1,
                                 'region_base': 0.5,
                                 'region_grad_limit': 1.5,
                                 'stage_boundaries': (50, 90),
                                 'type': 'FitFirstReEDLLoss',
                                 'region_release_start': 10,
                                 'pixel_transfer_epochs': 30},
                 'norm_cfg': {'requires_grad': True, 'type': 'SyncBN'},
                 'num_classes': 2,
                 'type': 'FSFOriginalUNetEDLHead',
                 'use_batchnorm': True},
 'neck': {'fdm_options': {'attenuation_cap': 0.75, 'match_score_floor': 0.65},
          'record_diagnostics': True,
          'residual_budget': 0.25,
          'type': 'RVSASDMFSFNeck',
          'widths': (192, 128, 64, 32)},
 'test_cfg': {'mode': 'whole'},
 'threshold': 0.5,
 'train_cfg': {},
 'type': 'SiamEncoderDecoderCD_EDL_MultiScale'}

model_wrapper_cfg = {'find_unused_parameters': True, 'type': 'MMDistributedDataParallel'}

norm_cfg = {'requires_grad': True, 'type': 'SyncBN'}

optim_wrapper = {'constructor': 'LayerDecayOptimizerConstructor_ViT',
 'loss_scale': 'dynamic',
 'optimizer': {'betas': (0.9, 0.999), 'lr': 6e-05, 'type': 'AdamW', 'weight_decay': 0.05},
 'paramwise_cfg': {'layer_decay_rate': 0.9, 'num_layers': 12},
 'type': 'AmpOptimWrapper'}

param_scheduler = [{'begin': 0,
  'by_epoch': True,
  'convert_to_iter_based': True,
  'end': 5,
  'start_factor': 1e-06,
  'type': 'LinearLR'},
 {'T_max': 195, 'begin': 5, 'by_epoch': True, 'end': 200, 'type': 'CosineAnnealingLR'}]

resume = False

test_cfg = {'type': 'TestLoop'}

test_dataloader = {'batch_size': 1,
 'dataset': {'data_prefix': {'img_path_from': 'val/A',
                             'img_path_to': 'val/B',
                             'seg_map_path': 'val/label'},
             'data_root': 'datasets/ht_illegal',
             'pipeline': [{'type': 'MultiImgLoadImageFromFile'},
                          {'type': 'MultiImgLoadAnnotations'},
                          {'type': 'MultiImgPackSegInputs'}],
             'type': 'HTChangeSynthetic_Dataset'},
 'num_workers': 8,
 'persistent_workers': True,
 'sampler': {'shuffle': False, 'type': 'DefaultSampler'}}

test_evaluator = {'iou_metrics': ['mFscore', 'mIoU'], 'type': 'mmseg.IoUMetric'}

test_pipeline = [{'type': 'MultiImgLoadImageFromFile'},
 {'type': 'MultiImgLoadAnnotations'},
 {'type': 'MultiImgPackSegInputs'}]

train_cfg = {'max_epochs': 200, 'type': 'EpochBasedTrainLoop', 'val_interval': 10}

train_dataloader = {'batch_size': 32,
 'dataset': {'data_prefix': {'img_path_from': 'train/A',
                             'img_path_to': 'train/B',
                             'seg_map_path': 'train/label'},
             'data_root': 'datasets/ht_illegal',
             'pipeline': [{'type': 'MultiImgLoadImageFromFile'},
                          {'type': 'MultiImgLoadAnnotations'},
                          {'type': 'PairValidateShapes'},
                          {'prob': 0.5, 'type': 'PairExchangeTime'},
                          {'brightness_delta': 10,
                           'contrast_range': (0.8, 1.2),
                           'hue_delta': 15,
                           'min_hue_delta': 5,
                           'prob': 0.3,
                           'saturation_range': (0.8, 1.2),
                           'type': 'PairPhotoMetricDistortion'},
                          {'area_range': (0.03, 0.12),
                           'max_pixels': 9000,
                           'min_pixels': 300,
                           'p_shadow': 0.5,
                           'prob': 0.3,
                           'protect_changed': True,
                           'protection_margin_px': 3,
                           'type': 'PairCloudShadowOrCloud'},
                          {'max_shift_px': 7,
                           'min_shift_px': 2,
                           'op_weights': (1.0, 0.0, 0.0),
                           'prob': 0.5,
                           'rotate_degree': (-5, 5),
                           'shift_axes': 'independent',
                           'type': 'PairGeometricAug'},
                          {'crop_size': (256, 256),
                           'min_valid_ratio': 0.95,
                           'padding': 10,
                           'type': 'PairPadCropLast'},
                          {'type': 'MultiImgPackSegInputs'}],
             'type': 'HTChangeSynthetic_Dataset'},
 'num_workers': 16,
 'persistent_workers': True,
 'sampler': {'shuffle': True, 'type': 'DefaultSampler'}}

train_pipeline = [{'type': 'MultiImgLoadImageFromFile'},
 {'type': 'MultiImgLoadAnnotations'},
 {'type': 'PairValidateShapes'},
 {'prob': 0.5, 'type': 'PairExchangeTime'},
 {'brightness_delta': 10,
  'contrast_range': (0.8, 1.2),
  'hue_delta': 15,
  'min_hue_delta': 5,
  'prob': 0.3,
  'saturation_range': (0.8, 1.2),
  'type': 'PairPhotoMetricDistortion'},
 {'area_range': (0.03, 0.12),
  'max_pixels': 9000,
  'min_pixels': 300,
  'p_shadow': 0.5,
  'prob': 0.3,
  'protect_changed': True,
  'protection_margin_px': 3,
  'type': 'PairCloudShadowOrCloud'},
 {'max_shift_px': 7,
  'min_shift_px': 2,
  'op_weights': (1.0, 0.0, 0.0),
  'prob': 0.5,
  'rotate_degree': (-5, 5),
  'shift_axes': 'independent',
  'type': 'PairGeometricAug'},
 {'crop_size': (256, 256), 'min_valid_ratio': 0.95, 'padding': 10, 'type': 'PairPadCropLast'},
 {'type': 'MultiImgPackSegInputs'}]

val_cfg = {'type': 'ValLoop'}

val_dataloader = {'batch_size': 1,
 'dataset': {'data_prefix': {'img_path_from': 'val/A',
                             'img_path_to': 'val/B',
                             'seg_map_path': 'val/label'},
             'data_root': 'datasets/ht_illegal',
             'pipeline': [{'type': 'MultiImgLoadImageFromFile'},
                          {'keep_ratio': True, 'scale': (256, 256), 'type': 'MultiImgResize'},
                          {'type': 'MultiImgLoadAnnotations'},
                          {'type': 'MultiImgPackSegInputs'}],
             'type': 'HTChangeSynthetic_Dataset'},
 'num_workers': 8,
 'persistent_workers': True,
 'sampler': {'shuffle': False, 'type': 'DefaultSampler'}}

val_evaluator = {'iou_metrics': ['mFscore', 'mIoU'], 'type': 'mmseg.IoUMetric'}

val_pipeline = [{'type': 'MultiImgLoadImageFromFile'},
 {'keep_ratio': True, 'scale': (256, 256), 'type': 'MultiImgResize'},
 {'type': 'MultiImgLoadAnnotations'},
 {'type': 'MultiImgPackSegInputs'}]

vis_backends = [{'type': 'CDLocalVisBackend'}]

visualizer = {'alpha': 1.0,
 'name': 'visualizer',
 'type': 'CDLocalVisualizer',
 'vis_backends': [{'type': 'CDLocalVisBackend'}]}

work_dir = 'runs/fsf_5090'

