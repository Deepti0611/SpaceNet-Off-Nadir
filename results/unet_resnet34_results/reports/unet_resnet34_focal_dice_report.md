# Experiment 8 — U-Net ResNet34: Focal + Dice

## Overall test performance

Test images: 18

| Metric | Score |
|---|---:|
| IoU | 0.2442 |
| Dice | 0.3926 |
| Precision | 0.5250 |
| Recall | 0.3135 |
| F1 | 0.3926 |

## Angle-wise test performance

| Angle (degrees) | Samples | IoU | Dice | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 3 | 0.3051 | 0.4676 | 0.6195 | 0.3755 | 0.4676 |
| 10 | 3 | 0.2972 | 0.4582 | 0.5845 | 0.3768 | 0.4582 |
| 29 | 3 | 0.2039 | 0.3388 | 0.5121 | 0.2531 | 0.3388 |
| 39 | 3 | 0.2837 | 0.4420 | 0.5458 | 0.3714 | 0.4420 |
| 47 | 3 | 0.2469 | 0.3960 | 0.5178 | 0.3206 | 0.3960 |
| 53 | 3 | 0.1355 | 0.2387 | 0.3414 | 0.1835 | 0.2387 |

## Training summary

| Metric | First epoch | Final epoch |
|---|---:|---:|
| Train Loss | 0.9514 | 0.3429 |
| Validation Loss | 0.8242 | 0.8598 |
| Train Iou | 0.1264 | 0.6920 |
| Validation Iou | 0.1709 | 0.1561 |
| Train Dice | N/A | N/A |
| Validation Dice | 0.2824 | 0.2603 |

Best validation IoU epoch: 5
Best validation IoU: 0.2684
Validation Dice at that epoch: 0.4114

## Convergence and possible overfitting

- Minimum paired validation loss: 0.7129 at epoch 5; final paired validation loss: 0.8598.
- Training loss falls while validation loss rises after its minimum: possible overfitting.
- Final train minus validation IoU: 0.5359. Interpret only if aggregation methods are comparable.

## Off-nadir robustness

- Mean angle IoU (unweighted): 0.2454
- Population standard deviation: 0.0599
- Best angle: 7° (IoU 0.3051)
- Worst angle: 53° (IoU 0.1355)
- Best-to-worst IoU drop: 0.1696
- Signed lowest-to-highest angle IoU drop (7° to 53°): 0.1696

## Graphs

![training_summary.png](../graphs/individual/unet_resnet34_focal_dice/training_summary.png)
![loss_curve.png](../graphs/individual/unet_resnet34_focal_dice/loss_curve.png)
![iou_curve.png](../graphs/individual/unet_resnet34_focal_dice/iou_curve.png)
![dice_curve.png](../graphs/individual/unet_resnet34_focal_dice/dice_curve.png)
![angle_iou.png](../graphs/individual/unet_resnet34_focal_dice/angle_iou.png)

## Interpretation limits

These are foreground pixel segmentation metrics, not an image classification report. Small test sets and potentially different metric aggregation conventions limit conclusions. Best validation epoch is not independent test performance.
