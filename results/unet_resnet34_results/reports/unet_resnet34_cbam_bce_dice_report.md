# Experiment 7 — U-Net ResNet34: CBAM + BCE + Dice

## Overall test performance

Test images: 18

| Metric | Score |
|---|---:|
| IoU | 0.2756 |
| Dice | 0.4322 |
| Precision | 0.4027 |
| Recall | 0.4662 |
| F1 | 0.4322 |

## Angle-wise test performance

| Angle (degrees) | Samples | IoU | Dice | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 3 | 0.3375 | 0.5047 | 0.4824 | 0.5291 | 0.5047 |
| 10 | 3 | 0.3261 | 0.4918 | 0.4774 | 0.5071 | 0.4918 |
| 29 | 3 | 0.2694 | 0.4245 | 0.4440 | 0.4066 | 0.4245 |
| 39 | 3 | 0.3171 | 0.4815 | 0.4258 | 0.5541 | 0.4815 |
| 47 | 3 | 0.2421 | 0.3898 | 0.3380 | 0.4602 | 0.3898 |
| 53 | 3 | 0.1821 | 0.3081 | 0.2815 | 0.3403 | 0.3081 |

## Training summary

| Metric | First epoch | Final epoch |
|---|---:|---:|
| Train Loss | 1.4636 | 0.6015 |
| Validation Loss | 1.2952 | 1.0445 |
| Train Iou | N/A | N/A |
| Validation Iou | 0.2469 | 0.1980 |
| Train Dice | N/A | N/A |
| Validation Dice | 0.3769 | 0.3243 |

Best validation IoU epoch: 5
Best validation IoU: 0.3335
Validation Dice at that epoch: 0.4858

## Convergence and possible overfitting

- Minimum paired validation loss: 0.9560 at epoch 8; final paired validation loss: 1.0445.
- Training loss falls while validation loss rises after its minimum: possible overfitting.
- Paired training and validation IoU unavailable.

## Off-nadir robustness

- Mean angle IoU (unweighted): 0.2791
- Population standard deviation: 0.0547
- Best angle: 7° (IoU 0.3375)
- Worst angle: 53° (IoU 0.1821)
- Best-to-worst IoU drop: 0.1554
- Signed lowest-to-highest angle IoU drop (7° to 53°): 0.1554

## Graphs

![training_summary.png](../graphs/individual/unet_resnet34_cbam_bce_dice/training_summary.png)
![loss_curve.png](../graphs/individual/unet_resnet34_cbam_bce_dice/loss_curve.png)
![iou_curve.png](../graphs/individual/unet_resnet34_cbam_bce_dice/iou_curve.png)
![dice_curve.png](../graphs/individual/unet_resnet34_cbam_bce_dice/dice_curve.png)
![angle_iou.png](../graphs/individual/unet_resnet34_cbam_bce_dice/angle_iou.png)

## Interpretation limits

These are foreground pixel segmentation metrics, not an image classification report. Small test sets and potentially different metric aggregation conventions limit conclusions. Best validation epoch is not independent test performance.
