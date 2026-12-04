# Experiment 5 — U-Net ResNet34: Perspective augmentation

## Overall test performance

Test images: 18

| Metric | Score |
|---|---:|
| IoU | 0.2913 |
| Dice | 0.4512 |
| Precision | 0.5339 |
| Recall | 0.3907 |
| F1 | 0.4512 |

## Angle-wise test performance

| Angle (degrees) | Samples | IoU | Dice | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 3 | 0.3940 | 0.5653 | 0.6427 | 0.5045 | 0.5653 |
| 10 | 3 | 0.3572 | 0.5263 | 0.6137 | 0.4608 | 0.5263 |
| 29 | 3 | 0.2780 | 0.4351 | 0.5934 | 0.3434 | 0.4351 |
| 39 | 3 | 0.3446 | 0.5125 | 0.5578 | 0.4740 | 0.5125 |
| 47 | 3 | 0.2479 | 0.3973 | 0.4456 | 0.3584 | 0.3973 |
| 53 | 3 | 0.1431 | 0.2504 | 0.3265 | 0.2030 | 0.2504 |

## Training summary

| Metric | First epoch | Final epoch |
|---|---:|---:|
| Train Loss | 1.5747 | 0.6111 |
| Validation Loss | 1.3283 | 0.8420 |
| Train Iou | N/A | N/A |
| Validation Iou | 0.2017 | 0.3400 |
| Train Dice | N/A | N/A |
| Validation Dice | 0.3238 | 0.4889 |

Best validation IoU epoch: 10
Best validation IoU: 0.3400
Validation Dice at that epoch: 0.4889

## Convergence and possible overfitting

- Minimum paired validation loss: 0.8420 at epoch 10; final paired validation loss: 0.8420.
- No opposing loss trend detected by this simple endpoint check; this does not rule out overfitting.
- Paired training and validation IoU unavailable.

## Off-nadir robustness

- Mean angle IoU (unweighted): 0.2941
- Population standard deviation: 0.0834
- Best angle: 7° (IoU 0.3940)
- Worst angle: 53° (IoU 0.1431)
- Best-to-worst IoU drop: 0.2509
- Signed lowest-to-highest angle IoU drop (7° to 53°): 0.2509

## Graphs

![training_summary.png](../graphs/individual/unet_resnet34_perspective/training_summary.png)
![loss_curve.png](../graphs/individual/unet_resnet34_perspective/loss_curve.png)
![iou_curve.png](../graphs/individual/unet_resnet34_perspective/iou_curve.png)
![dice_curve.png](../graphs/individual/unet_resnet34_perspective/dice_curve.png)
![angle_iou.png](../graphs/individual/unet_resnet34_perspective/angle_iou.png)

## Interpretation limits

These are foreground pixel segmentation metrics, not an image classification report. Small test sets and potentially different metric aggregation conventions limit conclusions. Best validation epoch is not independent test performance.
