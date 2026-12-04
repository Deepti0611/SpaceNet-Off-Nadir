# Experiment 9 — U-Net ResNet34: CBAM + Focal + Dice

## Overall test performance

Test images: 18

| Metric | Score |
|---|---:|
| IoU | 0.2023 |
| Dice | 0.3365 |
| Precision | 0.3350 |
| Recall | 0.3381 |
| F1 | 0.3365 |

## Angle-wise test performance

| Angle (degrees) | Samples | IoU | Dice | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 3 | 0.2506 | 0.4008 | 0.3930 | 0.4088 | 0.4008 |
| 10 | 3 | 0.2397 | 0.3867 | 0.3770 | 0.3969 | 0.3867 |
| 29 | 3 | 0.1784 | 0.3027 | 0.3286 | 0.2806 | 0.3027 |
| 39 | 3 | 0.2053 | 0.3407 | 0.3309 | 0.3511 | 0.3407 |
| 47 | 3 | 0.1740 | 0.2964 | 0.2949 | 0.2979 | 0.2964 |
| 53 | 3 | 0.1681 | 0.2878 | 0.2824 | 0.2933 | 0.2878 |

## Training summary

| Metric | First epoch | Final epoch |
|---|---:|---:|
| Train Loss | 0.9794 | 0.4426 |
| Validation Loss | 0.8734 | 0.8451 |
| Train Iou | 0.1630 | 0.7166 |
| Validation Iou | 0.2822 | 0.1511 |
| Train Dice | N/A | N/A |
| Validation Dice | 0.4183 | 0.2564 |

Best validation IoU epoch: 6
Best validation IoU: 0.3522
Validation Dice at that epoch: 0.5058

## Convergence and possible overfitting

- Minimum paired validation loss: 0.6996 at epoch 6; final paired validation loss: 0.8451.
- Training loss falls while validation loss rises after its minimum: possible overfitting.
- Final train minus validation IoU: 0.5655. Interpret only if aggregation methods are comparable.

## Off-nadir robustness

- Mean angle IoU (unweighted): 0.2027
- Population standard deviation: 0.0324
- Best angle: 7° (IoU 0.2506)
- Worst angle: 53° (IoU 0.1681)
- Best-to-worst IoU drop: 0.0825
- Signed lowest-to-highest angle IoU drop (7° to 53°): 0.0825

## Graphs

![training_summary.png](../graphs/individual/unet_resnet34_cbam_focal_dice/training_summary.png)
![loss_curve.png](../graphs/individual/unet_resnet34_cbam_focal_dice/loss_curve.png)
![iou_curve.png](../graphs/individual/unet_resnet34_cbam_focal_dice/iou_curve.png)
![dice_curve.png](../graphs/individual/unet_resnet34_cbam_focal_dice/dice_curve.png)
![angle_iou.png](../graphs/individual/unet_resnet34_cbam_focal_dice/angle_iou.png)

## Interpretation limits

These are foreground pixel segmentation metrics, not an image classification report. Small test sets and potentially different metric aggregation conventions limit conclusions. Best validation epoch is not independent test performance.
