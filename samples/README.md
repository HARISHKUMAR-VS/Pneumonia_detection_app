# Sample X-rays

Three images from the test split of the Kermany et al. chest X-ray dataset,
included so the app can be tried without supplying your own X-ray. They were
never seen during training. Downscaled to 512px and re-encoded; the model
resizes to 224x224 anyway.

| File | Class | Model output |
|---|---|---|
| `normal.jpeg` | Normal | 0.010 |
| `bacterial.jpeg` | Bacterial pneumonia | 0.9999 |
| `viral.jpeg` | Viral pneumonia | 0.9999 |

These are clear, representative cases — not the model's hardest examples. See
the main README for honest performance on the full test set, including the
cases it gets wrong.

## Attribution

Kermany, Daniel; Zhang, Kang; Goldbaum, Michael (2018), *Labeled Optical
Coherence Tomography (OCT) and Chest X-Ray Images for Classification*,
Mendeley Data, V2. https://doi.org/10.17632/rscbjbr9sj.2

Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
