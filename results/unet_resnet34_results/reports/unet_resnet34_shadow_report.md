# Experiment 6 — U-Net ResNet34: Shadow augmentation

## Overall test performance

Test images: 18

| Metric | Score |
|---|---:|
| IoU | 0.2434 |
| Dice | 0.3915 |
| Precision | 0.2775 |
| Recall | 0.6649 |
| F1 | 0.3915 |

## Angle-wise test performance

| Angle (degrees) | Samples | IoU | Dice | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 3 | 0.3037 | 0.4659 | 0.3593 | 0.6627 | 0.4659 |
| 10 | 3 | 0.2969 | 0.4578 | 0.3441 | 0.6839 | 0.4578 |
| 29 | 3 | 0.2444 | 0.3928 | 0.2980 | 0.5763 | 0.3928 |
| 39 | 3 | 0.2524 | 0.4031 | 0.2841 | 0.6933 | 0.4031 |
| 47 | 3 | 0.2435 | 0.3916 | 0.2632 | 0.7642 | 0.3916 |
| 53 | 3 | 0.1664 | 0.2854 | 0.1863 | 0.6093 | 0.2854 |

## Training summary

| Metric | First epoch | Final epoch |
|---|---:|---:|
| Train Loss | 1.4627 | 0.4616 |
| Validation Loss | 1.2126 | 1.0500 |
| Train Iou | N/A | N/A |
| Validation Iou | 0.2705 | 0.2031 |
| Train Dice | N/A | N/A |
| Validation Dice | 0.4042 | 0.3278 |

Best validation IoU epoch: 2
Best validation IoU: 0.3472
Validation Dice at that epoch: 0.4976

## Convergence and possible overfitting

- Minimum paired validation loss: 0.8879 at epoch 5; final paired validation loss: 1.0500.
- Training loss falls while validation loss rises after its minimum: possible overfitting.
- Paired training and validation IoU unavailable.

## Off-nadir robustness

- Mean angle IoU (unweighted): 0.2512
- Population standard deviation: 0.0450
- Best angle: 7° (IoU 0.3037)
- Worst angle: 53° (IoU 0.1664)
- Best-to-worst IoU drop: 0.1373
- Signed lowest-to-highest angle IoU drop (7° to 53°): 0.1373

## Graphs

![training_summary.png](../graphs/individual/unet_resnet34_shadow/training_summary.png)
![loss_curve.png](../graphs/individual/unet_resnet34_shadow/loss_curve.png)
![iou_curve.png](../graphs/individual/unet_resnet34_shadow/iou_curve.png)
![dice_curve.png](../graphs/individual/unet_resnet34_shadow/dice_curve.png)
![angle_iou.png](../graphs/individual/unet_resnet34_shadow/angle_iou.png)

## Interpretation limits

These are foreground pixel segmentation metrics, not an image classification report. Small test sets and potentially different metric aggregation conventions limit conclusions. Best validation epoch is not independent test performance.
