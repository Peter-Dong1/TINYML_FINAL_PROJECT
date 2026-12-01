## From A's decoder (epoch 46), 4 epochs; epoch 0 = before any update; reference = sw_a_ctrl (enc-lr 0)
| run | ep | seg | hbox | dbox | dF1 | mse | nmse | 1-cos | gn_enc | gn_dec |
|---|---|---|---|---|---|---|---|---|---|---|
| sw_a_ctrl | 0 | 0.7990 | 0.4160 | 0.5137 | 0.6581 | – | – | – | – | – |
| sw_a_ctrl | 1 | 0.7990 | 0.4163 | 0.5053 | 0.6405 | 0.0000 | 0.0000 | 0.0000 | 2116 | 21 |
| sw_a_ctrl | 2 | 0.7990 | 0.4222 | 0.5233 | 0.6542 | 0.0000 | 0.0000 | 0.0000 | 2118 | 21 |
| sw_a_ctrl | 3 | 0.7990 | 0.4199 | 0.5066 | 0.6346 | 0.0000 | 0.0000 | 0.0000 | 2181 | 21 |
| sw_a_ctrl | 4 | 0.7990 | 0.4239 | 0.5049 | 0.6411 | 0.0000 | 0.0000 | 0.0000 | 2073 | 20 |
| sw_a_lr1e-6 | 0 | 0.7990 | 0.4160 | 0.5137 | 0.6581 | – | – | – | – | – |
| sw_a_lr1e-6 | 1 | 0.7940 | 0.4130 | 0.4918 | 0.6316 | 0.0006 | 0.0535 | 0.0290 | 2196 | 22 |
| sw_a_lr1e-6 | 2 | 0.8049 | 0.4079 | 0.4754 | 0.6499 | 0.0012 | 0.1196 | 0.0648 | 1706 | 21 |
| sw_a_lr1e-6 | 3 | 0.8090 | 0.4230 | 0.5042 | 0.6266 | 0.0012 | 0.1119 | 0.0616 | 1451 | 19 |
| sw_a_lr1e-6 | 4 | 0.8044 | 0.4345 | 0.5245 | 0.6497 | 0.0010 | 0.0938 | 0.0521 | 1358 | 19 |
| sw_a_lr3e-6 | 0 | 0.7990 | 0.4160 | 0.5137 | 0.6581 | – | – | – | – | – |
| sw_a_lr3e-6 | 1 | 0.7884 | 0.2812 | 0.3539 | 0.5618 | 0.0013 | 0.1275 | 0.0680 | 2388 | 23 |
| sw_a_lr3e-6 | 2 | 0.7771 | 0.3085 | 0.3677 | 0.5746 | 0.0037 | 0.3565 | 0.1913 | 2210 | 22 |
| sw_a_lr3e-6 | 3 | 0.7789 | 0.3253 | 0.3948 | 0.5956 | 0.0031 | 0.2949 | 0.1596 | 1266 | 20 |
| sw_a_lr3e-6 | 4 | 0.7859 | 0.3800 | 0.4511 | 0.6180 | 0.0024 | 0.2368 | 0.1270 | 1024 | 18 |
| sw_a_lr1e-5 | 0 | 0.7990 | 0.4160 | 0.5137 | 0.6581 | – | – | – | – | – |
| sw_a_lr1e-5 | 1 | 0.5630 | 0.0407 | 0.0443 | 0.4668 | 0.0099 | 0.9589 | 0.4341 | 2264 | 34 |
| sw_a_lr1e-5 | 2 | 0.5642 | 0.0608 | 0.0627 | 0.4776 | 0.0176 | 1.7079 | 0.7603 | 171 | 31 |
| sw_a_lr1e-5 | 3 | 0.5683 | 0.0691 | 0.0872 | 0.4982 | 0.0167 | 1.6158 | 0.7350 | 190 | 28 |
| sw_a_lr1e-5 | 4 | 0.5707 | 0.0749 | 0.0935 | 0.5202 | 0.0160 | 1.5469 | 0.7136 | 171 | 28 |
| sw_a_lr1e-5_joint | 0 | 0.7990 | 0.4160 | 0.5137 | 0.6581 | – | – | – | – | – |
| sw_a_lr1e-5_joint | 1 | 0.5593 | 0.0525 | 0.0621 | 0.4680 | 0.0106 | 1.0254 | 0.4624 | 1900 | 33 |
| sw_a_lr1e-5_joint | 2 | 0.5635 | 0.0717 | 0.0933 | 0.4585 | 0.0176 | 1.7066 | 0.7631 | 214 | 28 |
| sw_a_lr1e-5_joint | 3 | 0.5538 | 0.0601 | 0.0773 | 0.5168 | 0.0165 | 1.5942 | 0.7325 | 165 | 26 |
| sw_a_lr1e-5_joint | 4 | 0.5545 | 0.0761 | 0.0910 | 0.5216 | 0.0150 | 1.4516 | 0.6983 | 145 | 26 |
| sw_a_lr1e-6_last | 0 | 0.7990 | 0.4160 | 0.5137 | 0.6581 | – | – | – | – | – |
| sw_a_lr1e-6_last | 1 | 0.8077 | 0.4260 | 0.5145 | 0.6478 | 0.0003 | 0.0332 | 0.0183 | 1656 | 21 |
| sw_a_lr1e-6_last | 2 | 0.7955 | 0.4205 | 0.4862 | 0.6511 | 0.0009 | 0.0868 | 0.0474 | 1310 | 20 |
| sw_a_lr1e-6_last | 3 | 0.8093 | 0.4369 | 0.5042 | 0.6573 | 0.0009 | 0.0865 | 0.0474 | 1104 | 20 |
| sw_a_lr1e-6_last | 4 | 0.8081 | 0.4326 | 0.5166 | 0.6499 | 0.0008 | 0.0735 | 0.0408 | 1054 | 19 |
| sw_a_lr1e-5_nmse | 0 | 0.7990 | 0.4160 | 0.5137 | 0.6581 | – | – | – | – | – |

## From A's decoder, 8 epochs (longer check of the best LR vs its control)
| run | ep | seg | hbox | dbox | dF1 | mse | nmse | 1-cos | gn_enc | gn_dec |
|---|---|---|---|---|---|---|---|---|---|---|

## From scratch (epoch 1 decoder-only), vs run A at the same epoch (A evaluates every 2 epochs)
| run | ep | seg | hbox | dbox | dF1 | mse | nmse | 1-cos | gn_enc | gn_dec | A same ep: seg / hbox / dbox |
|---|---|---|---|---|---|---|---|---|---|---|---|

## Diagnostics (results/ft_diag.json)
```
{
  "B_rel_weight_change": {
    "backbone.stage0": 0.00423,
    "backbone.stage1": 0.00717,
    "backbone.stage2": 0.00558,
    "backbone.stage3": 0.00363,
    "backbone.stage4": 0.0075,
    "neck": 0.01586,
    "norm": 0.01618
  },
  "B_ckpt_epoch": 23,
  "F_stats": {
    "mean": -0.003296,
    "var": 0.010056,
    "mean_sq": 0.010067,
    "chan_var_mean": 0.007763,
    "abs_max": 0.904226,
    "loc_norm_mean": 1.595599,
    "B_mse": 0.006664,
    "B_nmse": 0.662698,
    "B_1mcos": 0.45312
  },
  "grad_norm_dec": 25.465,
  "grad_norm_wrt_F": 3.4403,
  "grad_norm_enc_per_module": {
    "backbone.stage0": 116.798,
    "backbone.stage1": 45.441,
    "backbone.stage2": 29.066,
    "backbone.stage3": 1867.924,
    "backbone.stage4": 2480.751,
    "neck": 649.195,
    "norm": 19.535
  },
  "grad_norm_enc_total": 3175.161,
  "top_param_grads_last_batch": [
    [
      "backbone.stages.4.op_list.2.local_module.main.point_conv.conv.weight",
      2371.33
    ],
    [
      "backbone.stages.4.op_list.3.local_module.main.point_conv.conv.weight",
      2189.68
    ],
    [
      "backbone.stages.4.op_list.1.local_module.main.point_conv.conv.weight",
      2042.46
    ],
    [
      "backbone.stages.3.op_list.4.main.point_conv.conv.weight",
      1307.53
    ],
    [
      "backbone.stages.3.op_list.1.main.point_conv.conv.weight",
      1273.26
    ],
    [
      "backbone.stages.4.op_list.4.local_module.main.point_conv.conv.weight",
      1268.31
    ],
    [
      "backbone.stages.3.op_list.2.main.point_conv.conv.weight",
      1198.49
    ],
    [
      "neck.middle.op_list.3.main.point_conv.conv.weight",
      1046.97
    ],
    [
      "backbone.stages.3.op_list.3.main.point_conv.conv.weight",
      1022.65
    ],
    [
      "backbone.stages.3.op_list.0.main.point_conv.conv.weight",
      694.23
    ]
  ]
}
```
