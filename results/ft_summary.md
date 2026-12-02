| system | e2e_mIoU | cond_mIoU | box_mIoU | e2e_small | e2e_medium+large | presence_P | presence_R | presence_f1 | gt_box_seg_mIoU | sam3_box_seg_mIoU |
|---|---|---|---|---|---|---|---|---|---|---|
| final: head on SAM 3 boxes (seed 0) | 0.2459 | 0.2872 | 0.3239 | 0.1188 | 0.3104 | 0.6854 | 0.6456 | 0.6649 | 0.7905 | 0.7081 |
| final: head on human boxes (seed 0) | 0.2328 | 0.2384 | 0.2943 | 0.1231 | 0.2885 | 0.5903 | 0.8941 | 0.7111 | 0.7905 | 0.7081 |
| final: SAM 3 box -> EViT-SAM | 0.6334 | 0.7081 | 0.8022 | 0.5223 | 0.6899 | 0.8956 | 0.855 | 0.8748 | – | – |
| final: G-DINO + EViT-SAM | 0.556 | 0.6283 | 0.7105 | 0.369 | 0.6509 | 0.7439 | 0.8096 | 0.7754 | – | – |
| ft:A_big_multi | 0.3962 | 0.4522 | 0.5028 | 0.2271 | 0.4821 | 0.7269 | 0.7554 | 0.7409 | 0.7905 | 0.7081 |
| ft:A_big_single | 0.4031 | 0.4376 | 0.484 | 0.2326 | 0.4896 | 0.6809 | 0.7856 | 0.7295 | 0.7905 | 0.7081 |
| ft:A_coco | 0.3346 | 0.3896 | 0.4389 | 0.1607 | 0.4229 | 0.6696 | 0.7566 | 0.7105 | 0.7905 | 0.7081 |
| ft:A_nohr | 0.2288 | 0.2808 | 0.3305 | 0.1511 | 0.2682 | 0.6702 | 0.71 | 0.6895 | 0.7905 | 0.7081 |
| ft:A_s1 | 0.3352 | 0.3879 | 0.4311 | 0.1849 | 0.4116 | 0.6648 | 0.7453 | 0.7027 | 0.7905 | 0.7081 |
| ft:A_s2 | 0.3378 | 0.3929 | 0.4366 | 0.1925 | 0.4115 | 0.7273 | 0.6658 | 0.6952 | 0.7905 | 0.7081 |
| ft:A | 0.3444 | 0.3936 | 0.438 | 0.1973 | 0.419 | 0.6805 | 0.7251 | 0.7021 | 0.7905 | 0.7081 |

Seed groups (sample std):

| system | e2e_mIoU | cond_mIoU | box_mIoU | e2e_small | e2e_medium+large | presence_P | presence_R | presence_f1 | gt_box_seg_mIoU | sam3_box_seg_mIoU |
|---|---|---|---|---|---|---|---|---|---|---|
| ft:A mean±std (3 seeds: A, A_s1, A_s2) | 0.3391±0.0047 | 0.3915±0.0031 | 0.4352±0.0036 | 0.1916±0.0063 | 0.4140±0.0043 | 0.6909±0.0325 | 0.7121±0.0413 | 0.7000±0.0042 | 0.7905±0.0000 | 0.7081±0.0000 |
| final: head on SAM 3 boxes mean±std (3 seeds) | 0.2514±0.0058 | – | 0.3209±0.0045 | 0.1171±0.0020 | 0.3195±0.0096 | – | – | 0.6790±0.0140 | – | – |
| final: head on human boxes mean±std (3 seeds) | 0.2321±0.0179 | – | 0.2946±0.0077 | 0.1130±0.0099 | 0.2926±0.0249 | – | – | 0.7040±0.0111 | – | – |

Training data and dev selection (SAM 3 dev: mean of box mIoU and best F1):

| run | labels | pool_sets | pos_mode | pos_images | positives | targets | negatives | hard_neg | epochs | steps | best_epoch | dev_select | dev_box_iou | dev_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_big_multi | sam3 | pool,poolx,pooly | multi | 22949 | 38352 | 85678 | 520330 | 10.0 | 29 | 54056 | 26 | 0.6366 | 0.5828 | 0.6905 |
| A_big_single | sam3 | pool,poolx,pooly | single | 11797 | 14631 | 14631 | 520330 | 10.0 | 57 | 54606 | 56 | 0.6341 | 0.5938 | 0.6744 |
| A_coco | coco | pool | single | 3823 | 5453 | 5453 | 91503 | 0.0 | 80 | 24800 | 48 | 0.5462 | 0.4444 | 0.6479 |
| A_nohr | sam3 | pool | single | 3409 | 4732 | 4732 | 84813 | 0.0 | 80 | 22080 | 72 | 0.5272 | 0.39 | 0.6644 |
| A_s1 | sam3 | pool | single | 3409 | 4732 | 4732 | 84813 | 0.0 | 80 | 22080 | 74 | 0.6021 | 0.5375 | 0.6667 |
| A_s2 | sam3 | pool | single | 3409 | 4732 | 4732 | 84813 | 0.0 | 80 | 22080 | 70 | 0.6058 | 0.5361 | 0.6754 |
| A | sam3 | pool | single | 3409 | 4732 | 4732 | 84813 | 0.0 | 80 | 22080 | 66 | 0.5925 | 0.5276 | 0.6574 |

Latency (NVIDIA L40S, fp32, batch 1, 100 val queries):

- ft_decoder: {'median_ms': 11.73, 'p90_ms': 12.3, 'peak_mem_gb': 0.282, 'params_total': 40073893, 'breakdown_median_ms': {'encoder': 6.02, 'grounding_decoder': 3.39, 'prompt_enc+mask_decoder': 1.95}}
- old_head_same_process: {'median_ms': 9.09, 'p90_ms': 9.49, 'peak_mem_gb': 1.138, 'params_total': 35320150}
