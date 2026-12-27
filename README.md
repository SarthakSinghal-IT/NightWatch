# NightWatch • A tiny wildlife camera classifier

A CPU camera skips a confident familiar prediction. Otherwise it records and raises an alert. This is a benchmark prototype. It has no motion detector or camera hardware integration.

## Run locally

Use Python 3.13.18 in a clean environment. Install dependencies once. Inference needs no network or dataset.

    python -m pip install -r requirements.txt
    python inference.py path/to/photo.jpg

Keep config.json and camera.weights.h5 beside inference.py. Confidence means highest familiar softmax score, even for an unfamiliar output. It is not a probability of novelty. To reproduce, open notebook.ipynb in Colab and run all cells in order with internet for the initial download. Runtime and numerical results can vary with hardware and libraries.

## Data and split

[CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html), Krizhevsky, 2009. Keras fine labels. Familiar in output order: bear, camel, chimpanzee, elephant, kangaroo, leopard, snail, wolf. Held out: fox and tiger, close relatives of wolf and leopard. This makes rejection difficult. Seed 27, exact pixel duplicates excluded. Per familiar class: 400 training and 50 validation images from the official training split before augmentation. Official test counts in the above order followed by fox and tiger: [100, 100, 100, 100, 100, 100, 100, 100, 100, 100]. No unfamiliar images enter fitting, threshold selection or model selection.

## Controlled experiment

Two 3×3 convolutions with batch normalization and ReLU per block, then 2×2 max pooling. Increasing channels (32, 64, 96) lets deeper blocks combine features at lower resolution. Global averaging avoids a large dense head. Adam at 0.001, sparse cross-entropy for integer labels, batches of 64, up to 16 epochs with patience 5. Only the second run randomly mirrors training images to reduce reliance on orientation. Lowest validation loss wins (1.2756 vs 1.2328). Selected **Flip**.

Each model uses its own 15th percentile of familiar validation confidence. This targets roughly 15 unnecessary recordings per 100 familiar visits. A higher cutoff saves more unusual sightings but consumes more storage.

![Learning curves](curves.png)

## Test results

| Model    | Light   |   Cutoff |   Accuracy |   Macro F1 |   False record |   Miss |
|:---------|:--------|---------:|-----------:|-----------:|---------------:|-------:|
| Baseline | normal  |   0.3948 |     0.5650 |     0.5440 |         0.1462 | 0.8150 |
| Baseline | dim     |   0.3948 |     0.2825 |     0.2384 |         0.4375 | 0.5450 |
| Flip     | normal  |   0.3953 |     0.5775 |     0.5708 |         0.1562 | 0.9000 |
| Flip     | dim     |   0.3953 |     0.2913 |     0.2254 |         0.5500 | 0.3900 |

All rates are fractions. Accuracy and macro F1 use familiar top-1 predictions before rejection. False record is the fraction of familiar frames recorded. Miss is the fraction of unfamiliar frames skipped. Dim multiplies RGB values by 0.35 with the same cutoff. It simulates darkness without sensor noise.

## CPU budget

32×32 RGB, batch one. 205,928 parameters including non-trainable state. 2,552,592 bytes (2.434 MiB) on disk before ZIP. 33,325,824 MACs per image (convolution and dense kernels). Mean 30.34 ms for 100 eager CPU forward passes after 10 warm-ups including output materialization, excluding file I/O and resize.

## Error review

![False recordings above and missed unfamiliar animals below](errors.png)

bear → bear 0.381 (runner-up kangaroo 0.176). The highest score fell below the cutoff, so the camera recorded a familiar animal.

bear → kangaroo 0.380 (runner-up snail 0.259). The highest score fell below the cutoff, so the camera recorded a familiar animal.

bear → bear 0.338 (runner-up kangaroo 0.169). The highest score fell below the cutoff, so the camera recorded a familiar animal.

fox → wolf 0.442 (runner-up leopard 0.278). The classifier only has familiar labels. It assigned enough probability to one to skip this unfamiliar animal.

fox → kangaroo 0.398 (runner-up wolf 0.337). The classifier only has familiar labels. It assigned enough probability to one to skip this unfamiliar animal.

fox → kangaroo 0.469 (runner-up leopard 0.143). The classifier only has familiar labels. It assigned enough probability to one to skip this unfamiliar animal.

A closed-set softmax must distribute all probability among eight classes. Similar species can therefore pass even a high cutoff. Test with local camera footage before relying on alerts.

## What the comparison means

Flipping raised familiar accuracy by 1.25 percentage points and macro F1 by 0.027, but increased misses from 81.5% to 90%. The selected model recorded 125/800 familiar frames and skipped 180/200 unfamiliar ones. The validation criterion favored classification, so this is a poor alarm system despite meeting the hardware limits. For example, a bear scored 0.381 despite being the top prediction, below the 0.395 cutoff. A fox scored 0.442 as wolf, so a plausible canine confusion suppressed the alert. Dim light cut familiar accuracy from 57.75% to 29.13% and increased false recordings to 55%. The lower miss rate in darkness comes with substantially more recording. A follow-up should use separate development species to evaluate rejection and new unseen species for testing. These test animals were never used to retune the cutoff.
