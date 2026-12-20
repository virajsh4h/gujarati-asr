(.venv) meghm@RazerM:~/guj-asr$ python scripts/overfit.py
[NeMo W 2026-12-20 21:22:40 megatron_init:62] Megatron num_microbatches_calculator not found, using Apex version.
OneLogger: Setting error_handling_strategy to DISABLE_QUIETLY_AND_REPORT_METRIC_ERROR for rank (rank=0) with OneLogger disabled. To override: explicitly set error_handling_strategy parameter.
No exporters were provided. This means that no telemetry data will be collected.
[NeMo I 2026-12-20 21:22:46 mixins:184] Tokenizer SentencePieceTokenizer initialized with 5000 tokens
[NeMo W 2026-12-20 21:22:50 modelPT:188] If you intend to do training or fine-tuning, please call the ModelPT.setup_training_data() method and provide a valid configuration file to setup the train data loader.
    Train config : 
    manifest_filepath:
    - /home/sujith/asrTraining/filtermanifests/manifest_train_combined_all_clean_with_additional_nopunct_nocs_nodigit_singlescript_lower.jsonl
    sample_rate: 16000
    use_start_end_token: false
    batch_size: 48
    shuffle: true
    num_workers: 8
    pin_memory: true
    max_duration: 40
    min_duration: 0.1
    is_tarred: false
    tarred_audio_filepaths: null
    shuffle_n: 2048
    bucketing_strategy: synced_randomized
    bucketing_batch_size: null
    
[NeMo W 2026-12-20 21:22:50 modelPT:195] If you intend to do validation, please call the ModelPT.setup_validation_data() or ModelPT.setup_multiple_validation_data() method and provide a valid configuration file to setup the validation data loader(s). 
    Validation config : 
    manifest_filepath:
    - /home/sujith/asrTraining/finetuningDataset/manifest_valid_combined_all.json
    sample_rate: 16000
    max_duration: 20
    min_duration: 0.1
    batch_size: 16
    shuffle: false
    use_start_end_token: false
    num_workers: 8
    pin_memory: true
    
[NeMo W 2026-12-20 21:22:50 modelPT:202] Please call the ModelPT.setup_test_data() or ModelPT.setup_multiple_test_data() method and provide a valid configuration file to setup the test data loader(s).
    Test config : 
    manifest_filepath: null
    sample_rate: 16000
    batch_size: 16
    shuffle: false
    use_start_end_token: false
    num_workers: 8
    pin_memory: true
    
[NeMo I 2026-12-20 21:22:53 rnnt_models:226] Using RNNT Loss : tdt
    Loss tdt_kwargs: {'fastemit_lambda': 0.0, 'clamp': -1.0, 'durations': [0, 1, 2, 3, 4], 'sigma': 0.02, 'omega': 0.1}
[NeMo I 2026-12-20 21:22:53 rnnt_models:226] Using RNNT Loss : tdt
    Loss tdt_kwargs: {'fastemit_lambda': 0.0, 'clamp': -1.0, 'durations': [0, 1, 2, 3, 4], 'sigma': 0.02, 'omega': 0.1}
[NeMo I 2026-12-20 21:22:53 rnnt_models:226] Using RNNT Loss : tdt
    Loss tdt_kwargs: {'fastemit_lambda': 0.0, 'clamp': -1.0, 'durations': [0, 1, 2, 3, 4], 'sigma': 0.02, 'omega': 0.1}
[NeMo I 2026-12-20 21:22:58 save_restore_connector:285] Model EncDecHybridRNNTCTCBPEModel was successfully restored from /home/meghm/guj-asr/checkpoints/SraVaani-nemo-checkpoint.nemo.
trainiable params:  15.88 M
[NeMo W 2026-12-20 21:23:03 nemo_logging:364] /home/meghm/guj-asr/.venv/lib/python3.12/site-packages/numba_cuda/numba/cuda/dispatcher.py:748: NumbaPerformanceWarning: Grid size 1 will likely result in GPU under-utilization due to low occupancy.
      warn(errors.NumbaPerformanceWarning(msg))
    
[NeMo W 2026-12-20 21:23:03 nemo_logging:364] /home/meghm/guj-asr/.venv/lib/python3.12/site-packages/numba_cuda/numba/cuda/dispatcher.py:748: NumbaPerformanceWarning: Grid size 1 will likely result in GPU under-utilization due to low occupancy.
      warn(errors.NumbaPerformanceWarning(msg))
    
[NeMo W 2026-12-20 21:23:04 nemo_logging:364] /home/meghm/guj-asr/.venv/lib/python3.12/site-packages/numba_cuda/numba/cuda/dispatcher.py:748: NumbaPerformanceWarning: Grid size 1 will likely result in GPU under-utilization due to low occupancy.
      warn(errors.NumbaPerformanceWarning(msg))
    
step 01
 | tdt= 1.589658
 | ctc= 0.653242
 | total loss= 1.308733
 | grad= 55.58
[NeMo W 2026-12-20 21:23:05 nemo_logging:364] /home/meghm/guj-asr/.venv/lib/python3.12/site-packages/numba_cuda/numba/cuda/dispatcher.py:748: NumbaPerformanceWarning: Grid size 1 will likely result in GPU under-utilization due to low occupancy.
      warn(errors.NumbaPerformanceWarning(msg))
    
step 02
 | tdt= 1.005734
 | ctc= 0.568034
 | total loss= 0.874424
 | grad= 9.10
step 03
 | tdt= 0.968458
 | ctc= 0.503887
 | total loss= 0.829087
 | grad= 8.57
step 04
 | tdt= 0.931624
 | ctc= 0.442683
 | total loss= 0.784941
 | grad= 5.61
step 05
 | tdt= 0.959369
 | ctc= 0.387338
 | total loss= 0.787760
 | grad= 11.57
step 06
 | tdt= 0.927174
 | ctc= 0.340193
 | total loss= 0.751080
 | grad= 4.25
step 07
 | tdt= 0.926238
 | ctc= 0.297800
 | total loss= 0.737707
 | grad= 3.82
step 08
 | tdt= 0.923512
 | ctc= 0.260116
 | total loss= 0.724493
 | grad= 3.10
step 09
 | tdt= 0.921130
 | ctc= 0.226862
 | total loss= 0.712849
 | grad= 2.62
step 10
 | tdt= 0.922351
 | ctc= 0.197730
 | total loss= 0.704965
 | grad= 2.28
step 11
 | tdt= 0.921312
 | ctc= 0.172606
 | total loss= 0.696700
 | grad= 1.91
step 12
 | tdt= 0.920749
 | ctc= 0.150761
 | total loss= 0.689752
 | grad= 1.62
step 13
 | tdt= 0.920366
 | ctc= 0.131895
 | total loss= 0.683825
 | grad= 1.37
step 14
 | tdt= 0.920559
 | ctc= 0.115479
 | total loss= 0.679035
 | grad= 1.17
step 15
 | tdt= 0.921034
 | ctc= 0.101402
 | total loss= 0.675144
 | grad= 1.00
step 16
 | tdt= 0.925196
 | ctc= 0.089235
 | total loss= 0.674408
 | grad= 4.28
step 17
 | tdt= 0.920753
 | ctc= 0.079378
 | total loss= 0.668341
 | grad= 0.74
step 18
 | tdt= 0.920439
 | ctc= 0.070858
 | total loss= 0.665565
 | grad= 0.62
step 19
 | tdt= 0.920582
 | ctc= 0.063450
 | total loss= 0.663442
 | grad= 0.56
step 20
 | tdt= 0.922436
 | ctc= 0.057069
 | total loss= 0.662826
 | grad= 1.81
step 21
 | tdt= 0.920558
 | ctc= 0.051710
 | total loss= 0.659904
 | grad= 0.44
step 22
 | tdt= 0.921113
 | ctc= 0.047059
 | total loss= 0.658897
 | grad= 0.66
step 23
 | tdt= 0.920402
 | ctc= 0.042969
 | total loss= 0.657172
 | grad= 0.33
step 24
 | tdt= 0.920209
 | ctc= 0.039435
 | total loss= 0.655977
 | grad= 0.28
step 25
 | tdt= 0.920306
 | ctc= 0.036342
 | total loss= 0.655117
 | grad= 0.26
step 26
 | tdt= 0.923385
 | ctc= 0.033620
 | total loss= 0.656455
 | grad= 2.08
step 27
 | tdt= 0.920278
 | ctc= 0.031293
 | total loss= 0.653582
 | grad= 0.20
step 28
 | tdt= 0.920593
 | ctc= 0.029209
 | total loss= 0.653178
 | grad= 0.26
step 29
 | tdt= 0.929374
 | ctc= 0.027381
 | total loss= 0.658776
 | grad= 5.03
step 30
 | tdt= 0.920012
 | ctc= 0.025802
 | total loss= 0.651749
 | grad= 0.14
peak vram: 2.17 GB
(.venv) meghm@RazerM:~/guj-asr$ 