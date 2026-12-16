# Usage

This page complements the [Quickstart](../README.md#quickstart) of the README.

## Backends and devices

The ConvLSTM model comes in two implementations with the same architecture, optimizer and early stopping, one in TensorFlow/Keras (`nasodinn/trainer_tf.py`, the default) and one in PyTorch (`nasodinn/trainer_torch.py`). Only the library of the backend you use needs to be installed. For PyTorch, `pip install -e .[pytorch]` (or `pip install torch`) and set `backend='pytorch'` in `nasodinn`. The trained models are saved as `.keras` or `.pt` files and are loaded back with `load_trained_model`.

The data-driven parts (noise regimes, injections, annular PCA, patches and S/N curves) run on CPU with multiprocessing (`nproc` cores). The training of the ConvLSTM model and the inference run on the GPU when the backend finds one (CUDA on a cluster, [`tensorflow-metal`](https://developer.apple.com/metal/tensorflow-plugin/) or MPS on Apple silicon), otherwise on CPU. The detected devices are printed at the start when `verbose=True`.

## Full pipeline

The inputs are an ADI cube, its derotation angles, the normalized off-axis PSF and the pixel scale.

```python
from nasodinn import nasodinn

ns = nasodinn(cube, angles, psfn, pxscale, psf=psf,
              snr_range=[2, 4],        # S/N of the injected companions
              pc_range=[2, 32, 2],     # principal components 2, 4, ..., 30
              train_size=0.9, batch_size=64,
              thr_ninj_ann=50,         # synthetic cubes per annulus for the F1 thresholds
              apply_threshold=True,
              estimate_contrast=False, # set to True for the completeness contrast curve
              seed=0,                  # reproducible injections, splits and training
              foldername='results/my_target', nproc=12)
ns.run()
```

`run()` goes through the whole pipeline and writes everything in `foldername`:

| Folder | Content |
|---|---|
| `Regimes/` | figures of the noise-regime analysis |
| `Injection_fluxes/` | flux ranges used for the injections of each annulus |
| `Models/` | one trained model per noise regime (.keras or .pt, depending on the backend) |
| `Detection_map/` | confidence map (`detmap`), threshold map and F1 map (`thrmap_f1`), F1 curves, optimal thresholds, S/N maps |
| `report.txt` | the parameters of the run |

The steps can also be called one by one (`estimate_noise_regimes`, `generate_training`, `train_model`, `predict_detmap`, `threshold_detmap`), as done in the [tutorial](../tutorial/tutorial.ipynb).

The samples of each annulus are split into training and validation before the data augmentation, so that no augmented sample shares its parents between the two sets. The model kept after training is the one of the epoch with the best validation accuracy.

Processing one ADI sequence in one band typically takes 10 to 30 hours on 12 CPU cores. It depends mainly on the number of frames and on the contrast curve, which is the slowest step.

## Running on a cluster
`launch_nasodinn.py` submits one SLURM job per band through [DAWGZ](https://github.com/francois-rozet/dawgz) for SPHERE data from the High-Contrast Data Centre (IRDIS H2-H3 or IFS). It carries the settings of the F150 reprocessing.

```bash
pip install dawgz
python launch_nasodinn.py --dir-cube /path/to/target --save-dir /path/to/results --partition batch --cpus 12
python launch_nasodinn.py --dir-cube /path/to/target --save-dir /path/to/results --partition gpu --cpus 12 --gpus 1
```
