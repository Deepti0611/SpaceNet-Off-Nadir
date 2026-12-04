# Experiment 2 — U-Net ResNet34: Linear probing

## Overall test performance

Test images: 18

| Metric | Score |
|---|---:|
| IoU | 0.2163 |
| Dice | 0.3557 |
| Precision | 0.3260 |
| Recall | 0.3913 |
| F1 | 0.3557 |

## Angle-wise test performance

| Angle (degrees) | Samples | IoU | Dice | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 3 | 0.2161 | 0.3554 | 0.3383 | 0.3744 | 0.3554 |
| 10 | 3 | 0.2056 | 0.3411 | 0.3217 | 0.3631 | 0.3411 |
| 29 | 3 | 0.1557 | 0.2694 | 0.2575 | 0.2824 | 0.2694 |
| 39 | 3 | 0.2807 | 0.4383 | 0.3647 | 0.5491 | 0.4383 |
| 47 | 3 | 0.2657 | 0.4198 | 0.3641 | 0.4957 | 0.4198 |
| 53 | 3 | 0.1647 | 0.2829 | 0.2825 | 0.2833 | 0.2829 |

## Training summary

| Metric | First epoch | Final epoch |
|---|---:|---:|
| Train Loss | 1.4869 | 0.5597 |
| Validation Loss | 1.2934 | 1.0977 |
| Train Iou | N/A | N/A |
| Validation Iou | 0.1849 | 0.1821 |
| Train Dice | N/A | N/A |
| Validation Dice | 0.2990 | 0.3037 |

Best validation IoU epoch: 4
Best validation IoU: 0.2451
Validation Dice at that epoch: 0.3790

## Convergence and possible overfitting

- Minimum paired validation loss: 1.0274 at epoch 4; final paired validation loss: 1.0977.
- Training loss falls while validation loss rises after its minimum: possible overfitting.
- Paired training and validation IoU unavailable.

## Off-nadir robustness

- Mean angle IoU (unweighted): 0.2148
- Population standard deviation: 0.0466
- Best angle: 39° (IoU 0.2807)
- Worst angle: 29° (IoU 0.1557)
- Best-to-worst IoU drop: 0.1250
- Signed lowest-to-highest angle IoU drop (7° to 53°): 0.0514

## Graphs

![training_summary.png](../graphs/individual/unet_resnet34_linear_probe/training_summary.png)
![loss_curve.png](../graphs/individual/unet_resnet34_linear_probe/loss_curve.png)
![iou_curve.png](../graphs/individual/unet_resnet34_linear_probe/iou_curve.png)
![dice_curve.png](../graphs/individual/unet_resnet34_linear_probe/dice_curve.png)
![angle_iou.png](../graphs/individual/unet_resnet34_linear_probe/angle_iou.png)

## Interpretation limits

These are foreground pixel segmentation metrics, not an image classification report. Small test sets and potentially different metric aggregation conventions limit conclusions. Best validation epoch is not independent test performance.
