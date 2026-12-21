# DGCNN checkpoints for MFCAD++ (Table 4)

The files retain the original training checkpoints, including the model state, EMA shadow, epoch and training and validation records. The parameter counts below exclude EMA copies and normalization buffers.

| File | Variant | Parameters | Test accuracy | Test mIoU |
|---|---|---:|---:|---:|
| dgcnn_1layer_attention.pth | Channel and spatial attention | 872,762 | 97.02% | 91.18% |
| dgcnn_2layer_multiscale.pth | Multi-scale fusion with attention | 2,882,524 | 98.52% | 95.29% |
| dgcnn_3layer_baseline.pth | Baseline | 2,241,433 | 98.83% | 96.28% |
| dgcnn_4layer_baseline.pth | Baseline | 2,981,401 | 99.12% | 97.12% |

Test metrics come from archived experimental records. No new test inference was performed during packaging. The variants differ in architecture as well as depth.

Use the matching model definition for each file. The reported test procedure uses the model_state_dict entry and strict loading. The ema_shadow entry is separate. These are full PyTorch checkpoints containing NumPy metadata. Only load trusted checkpoints. Some PyTorch versions may require additional safe globals for NumPy metadata.

To verify the files from this directory on Linux, run `sha256sum -c SHA256SUMS.txt`.
