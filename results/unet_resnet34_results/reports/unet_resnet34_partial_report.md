# Experiment 3 — U-Net ResNet34: Partial fine-tuning

## Overall test performance

Test images: 18

| Metric | Score |
|---|---:|
| IoU | 0.2053 |
| Dice | 0.3406 |
| Precision | 0.3092 |
| Recall | 0.3792 |
| F1 | 0.3406 |

## Angle-wise test performance

| Angle (degrees) | Samples | IoU | Dice | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 3 | 0.2082 | 0.3447 | 0.3088 | 0.3900 | 0.3447 |
| 10 | 3 | 0.1835 | 0.3101 | 0.2725 | 0.3599 | 0.3101 |
| 29 | 3 | 0.1854 | 0.3128 | 0.2990 | 0.3280 | 0.3128 |
| 39 | 3 | 0.2478 | 0.3972 | 0.3404 | 0.4767 | 0.3972 |
| 47 | 3 | 0.2376 | 0.3839 | 0.3585 | 0.4133 | 0.3839 |
| 53 | 3 | 0.1690 | 0.2891 | 0.2731 | 0.3071 | 0.2891 |

## Training summary

| Metric | First epoch | Final epoch |
|---|---:|---:|
| Train Loss | 1.5845 | 0.5323 |
| Validation Loss | 1.2627 | 1.0533 |
| Train Iou | N/A | N/A |
| Validation Iou | 0.2151 | 0.1964 |
| Train Dice | N/A | N/A |
| Validation Dice | 0.3396 | 0.3212 |

Best validation IoU epoch: 4
Best validation IoU: 0.2964
Validation Dice at that epoch: 0.4430

## Convergence and possible overfitting

- Minimum paired validation loss: 0.9586 at epoch 5; final paired validation loss: 1.0533.
- Training loss falls while validation loss rises after its minimum: possible overfitting.
- Paired training and validation IoU unavailable.

## Off-nadir robustness

- Mean angle IoU (unweighted): 0.2053
- Population standard deviation: 0.0290
- Best angle: 39° (IoU 0.2478)
- Worst angle: 53° (IoU 0.1690)
- Best-to-worst IoU drop: 0.0788
- Signed lowest-to-highest angle IoU drop (7° to 53°): 0.0392

## Graphs

![training_summary.png](../graphs/individual/unet_resnet34_partial/training_summary.png)
![loss_curve.png](../graphs/individual/unet_resnet34_partial/loss_curve.png)
![iou_curve.png](../graphs/individual/unet_resnet34_partial/iou_curve.png)
![dice_curve.png](../graphs/individual/unet_resnet34_partial/dice_curve.png)
![angle_iou.png](../graphs/individual/unet_resnet34_partial/angle_iou.png)

## Interpretation limits

These are foreground pixel segmentation metrics, not an image classification report. Small test sets and potentially different metric aggregation conventions limit conclusions. Best validation epoch is not independent test performance.
