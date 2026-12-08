# CNN shift test and GPU speed test on CIFAR-10

Code and results for CUDO Compute's article "What are convolutional neural networks (CNNs)?". One script runs three experiments:

- **Part A, shift test:** trains five networks on CIFAR-10 (a feedforward MLP, a small CNN, the CNN with augmentation, a CNN with global average pooling, and that CNN with augmentation), then shifts every test image 0 to 8 pixels and records test accuracy and how often the predicted class changes.
- **Part B, speed test:** measures training and inference throughput for the small CNN (32x32 images) and ResNet-18 (224x224 images) in FP32 and FP16 mixed precision, each in the NCHW and channels-last memory layouts.
- **Part C, parameter count:** compares one 3x3 convolution with a dense layer that has the same input and output sizes.

The data split, seed and optimizer match mlp-vs-cnn-cifar10, the repository for the companion article on feedforward neural networks.

## Run it

```bash
pip install -r requirements.txt
python cnn_shift_and_speed.py                 # all three parts
python cnn_shift_and_speed.py --skip-speed    # parts A and C only
python cnn_shift_and_speed.py --dry-run       # random data, 2 epochs, quick check
```

Other options: `--epochs` (default 15), `--batch-size` (128), `--lr` (0.001), `--seed` (0), `--max-shift` (8), `--data` (`./data`). torchvision downloads CIFAR-10 (about 170 MB) on the first run.

## Results

Single NVIDIA T4 GPU, PyTorch 2.14.1, cuDNN 9.28. Full output in `results/run_log.txt`.

### Shift test

| Network | Parameters | Test accuracy | Changed by a 1-pixel shift | Changed by a 1 to 4 pixel shift | Training time |
| --- | --- | --- | --- | --- | --- |
| MLP (feedforward) | 1,707,274 | 52.1% | 19.2% | 54.2% | 10 s |
| CNN | 620,362 | 75.8% | 10.7% | 33.6% | 29 s |
| CNN + augmentation | 620,362 | 80.1% | 7.8% | 19.3% | 31 s |
| CNN-GAP | 94,538 | 70.3% | 9.6% | 27.2% | 28 s |
| CNN-GAP + augmentation | 94,538 | 69.8% | 7.5% | 18.4% | 31 s |

"Changed" is the share of the 10,000 test images whose predicted class differs from the prediction for the unshifted image. Augmentation means a random horizontal flip and a random shift of up to 4 pixels in each direction. Shifted images are filled with zeros, which after normalization is the average color of the training set, so at larger shifts part of the accuracy loss comes from lost image content.

### Speed test

Images per second, random input data, median of three timed runs of 50 steps.

| Model | Setting | Training | Inference |
| --- | --- | --- | --- |
| Small CNN, 32x32, batch 512 | FP32, NCHW | 30,944 | 85,271 |
| Small CNN, 32x32, batch 512 | FP32, channels-last | 26,757 | 75,098 |
| Small CNN, 32x32, batch 512 | FP16 mixed, NCHW | 47,529 | 142,781 |
| Small CNN, 32x32, batch 512 | FP16 mixed, channels-last | 60,280 | 163,165 |
| ResNet-18, 224x224, batch 64 | FP32, NCHW | 327 | 1,054 |
| ResNet-18, 224x224, batch 64 | FP32, channels-last | 268 | 795 |
| ResNet-18, 224x224, batch 64 | FP16 mixed, NCHW | 657 | 2,133 |
| ResNet-18, 224x224, batch 64 | FP16 mixed, channels-last | 894 | 2,501 |

### Parameter count

One 3x3 convolution from 3 to 32 channels on a 32x32 image has 896 parameters. A dense layer with the same 3,072 inputs and 32,768 outputs would have 100,696,064, which is 112,384 times as many.

## Files

- `cnn_shift_and_speed.py`: the script.
- `results/results_shift.json`: per-network summary for the shift test, plus the parameter count.
- `results/shift_curves.csv`: accuracy and consistency at each shift, horizontal and diagonal.
- `results/history_shift.csv`: training loss and validation accuracy by epoch.
- `results/results_speed.json`: speed test results.
- `results/run_log.txt`: printed output of the run.

## Reproducibility

- **Seeds:** each network starts from `torch.manual_seed(0)`, and the train and validation split uses its own fixed generator.
- **Data:** 45,000 training images, 5,000 for validation, and the standard 10,000 test images. Each network keeps the weights from its best validation epoch.
- **Determinism:** cuDNN convolutions are not bit-for-bit deterministic by default, so repeated runs on a GPU can differ in the second decimal place. The CNN scored 75.81% here and 75.86% in the companion repository.
- **Hardware:** a single NVIDIA T4. Speed results depend on the GPU, driver and library versions.

## License

MIT. See `LICENSE`.
