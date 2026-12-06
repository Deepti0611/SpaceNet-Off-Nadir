# Experiment 1 — U-Net ResNet34: Baseline

## Overall test performance

Test images: 18

| Metric | Score |
|---|---:|
| IoU | 0.2089 |
| Dice | 0.3456 |
| Precision | 0.4239 |
| Recall | 0.2917 |
| F1 | 0.3456 |

## Angle-wise test performance

| Angle (degrees) | Samples | IoU | Dice | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 3 | 0.2746 | 0.4309 | 0.5006 | 0.3782 | 0.4309 |
| 10 | 3 | 0.2638 | 0.4175 | 0.4862 | 0.3658 | 0.4175 |
| 29 | 3 | 0.1835 | 0.3100 | 0.4348 | 0.2409 | 0.3100 |
| 39 | 3 | 0.2294 | 0.3731 | 0.4479 | 0.3197 | 0.3731 |
| 47 | 3 | 0.1937 | 0.3246 | 0.4036 | 0.2714 | 0.3246 |
| 53 | 3 | 0.1156 | 0.2073 | 0.2561 | 0.1742 | 0.2073 |

## Training summary

| Metric | First epoch | Final epoch |
|---|---:|---:|
| Train Loss | 1.4049 | 0.4731 |
| Validation Loss | 1.1655 | 1.0841 |
| Train Iou | N/A | N/A |
| Validation Iou | 0.1741 | 0.1793 |
| Train Dice | N/A | N/A |
| Validation Dice | 0.2794 | 0.2985 |

Best validation IoU epoch: 5
Best validation IoU: 0.3182
Validation Dice at that epoch: 0.4706

## Convergence and possible overfitting

- Minimum paired validation loss: 0.8909 at epoch 5; final paired validation loss: 1.0841.
- Training loss falls while validation loss rises after its minimum: possible overfitting.
- Paired training and validation IoU unavailable.

## Off-nadir robustness

- Mean angle IoU (unweighted): 0.2101
- Population standard deviation: 0.0537
- Best angle: 7° (IoU 0.2746)
- Worst angle: 53° (IoU 0.1156)
- Best-to-worst IoU drop: 0.1589
- Signed lowest-to-highest angle IoU drop (7° to 53°): 0.1589

## Graphs

![training_summary.png](../graphs/individual/unet_resnet34/training_summary.png)
![loss_curve.png](../graphs/individual/unet_resnet34/loss_curve.png)
![iou_curve.png](../graphs/individual/unet_resnet34/iou_curve.png)
![dice_curve.png](../graphs/individual/unet_resnet34/dice_curve.png)
![angle_iou.png](../graphs/individual/unet_resnet34/angle_iou.png)

## Interpretation limits

These are foreground pixel segmentation metrics, not an image classification report. Small test sets and potentially different metric aggregation conventions limit conclusions. Best validation epoch is not independent test performance.
