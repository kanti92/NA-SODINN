# NA-SODINN

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19-orange.svg)](https://www.tensorflow.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)](https://pytorch.org/)
[![tests](https://github.com/kanti92/NA-SODINN/actions/workflows/tests.yml/badge.svg)](https://github.com/kanti92/NA-SODINN/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![A&A 2023](https://img.shields.io/badge/A%26A%202023-10.1051%2F0004--6361%2F202346085-8A2BE2.svg)](https://doi.org/10.1051/0004-6361/202346085)
[![A&A 2026](https://img.shields.io/badge/A%26A%202026-10.1051%2F0004--6361%2F202660463-8A2BE2.svg)](https://doi.org/10.1051/0004-6361/202660463)

NA-SODINN is a supervised deep learning algorithm designed for detecting substellar companions (i.e. exoplanets, brown dwarfs) in high-contrast imaging (HCI) data, specifically optimized for Angular Differential Imaging (ADI, [Marois et al. 2006](https://iopscience.iop.org/article/10.1086/500401)). It is based on SODINN ([Gomez Gonzalez et al. 2018](https://doi.org/10.1051/0004-6361/201731961)), its predecessor.

The algorithm is described in two papers:

- [Cantero et al. 2023, A&A 680, A86](https://doi.org/10.1051/0004-6361/202346085) introduces the method (noise regimes, patch sequences and S/N curves) and benchmarks it on the [Exoplanet Imaging Data Challenge](https://exoplanet-imaging-challenge.github.io/).
- [Cantero et al. 2026, A&A 714, A259](https://doi.org/10.1051/0004-6361/202660463) applies it to the 150 stars of the F150 sample of the SPHERE/SHINE survey. It adds the F1-score detection thresholds and the completeness-based contrast curves, recovers all the known companions of the sample and reports 13 new candidates.

This repository holds the code used for the second paper.

**Contents:** [Understanding ADI](#understanding-adi) · [The detection problem](#the-detection-problem) · [Overview of NA-SODINN](#overview-of-na-sodinn) · [Installation](#installation) · [Usage](#usage) · [Tutorial](#jupyter-notebook-tutorial) · [Repository layout](#repository-layout) · [Citation](#citation)

## Understanding ADI
Imaging exoplanets (point-like sources) through the ADI observing strategy can be summarized in few steps, as illustrated in Figure 1:
1. __Data acquisition:__ Different image exposures of the target are captured using a ground-based telescope equipped with a coronagraph and adaptive optics as the target crosses the zenith. The telescope operates in pupil-stabilized mode, which means the telescope’s derotator is turned off. As a result, the field of view (which contains the exoplanet) rotates naturally with the parallactic angle due to the Earth’s rotation, while the telescope’s optics remain fixed. This rotational motion helps to differentiate between planetary signals (which rotate) and image noise (which does not). These exposures, taken at different parallactic angles, form what is called the __ADI sequence__ (_Ai_ in Fig.1).
2. __PSF subtraction:__ After capturing the ADI sequence, the next step is to remove the noise, primarily caused by the residual starlight in the form of speckle noise, which overwhelms the signals of planets. The most commonly used technique for this is __Principal Component Analysis (PCA)__ (_Bi_ in Fig.1). This noise model is then subtracted from each frame in the ADI sequence, producing a new set of images called residual images, where both the speckle noise and the planetary signal are reduced (_Ci_ in Fig.1).
3. __Derotate residuals:__ After noise subtraction, the residual images are derotated based on their corresponding parallactic angles, aligning the planetary signals across all frames (_Di_ in Fig.1).
4. __Combination:__ Finally, the derotated residual images are combined (or collapsed) into a single image referred to as __ADI-PCA processed frame__ (_E_ in Fig.1). This final image flattens the remaining noise and enhances any planetary signals, making them easier to detect.

![ADI processing steps](images/pca.png)
*Figure 1: ADI processing steps. Ai: ADI sequence with i-frames. The red point on each frame represents the planet that is rotating around the star due to the Earth's rotation. The red line represents its trajectory. Bi: Modelling of the PSF of each frame using PCA. Ci: Residual images after subtracting the PSF model. Di: Residual images derotated according to the parallactic angle. E: Combining (using the median operation) all derotated images to produce the __processed frame__. Credit: Gomez Gonzalez (2018)*

 
## The detection problem
Detecting exoplanets in ADI-PCA processed frames (see Fig. 1) has traditionally relied on visually identifying pixel patches that resemble the instrumental Point Spread Function (PSF). However, this approach is limited by human perception, which is prone to bias and error. A common alternative is to use statistical metrics, such as S/N maps, to quantify potential detections. While these metrics provide valuable insights, they often struggle to capture the full complexity of planetary signals buried in noise, especially when the signals are weak or affected by noise artifacts. This is where NA-SODINN makes a significant impact.


## Overview of NA-SODINN
NA-SODINN reformulates the exoplanet detection task in ADI-PCA processed frames as a supervised learning problem. In supervised learning, a model is trained on labeled data to make predictions about unseen or future data. The term _supervised_ refers to the use of a ground truth or labeled examples where the desired output is already known (e.g., the presence or absence of an exoplanet). As a result, NA-SODINN learns to generalize and identify complex patterns in new, unseen data that usual visual inspection or statistical metrics often miss. This allows the algorithm to distinguish between real exoplanet signals and residual noise with much greater accuracy, significantly enhancing the detection capabilities.

### 1. The training set
 NA-SODINN trains a binary classifier using two types of data structures, patch sequences (3D) and S/N curves (2D). These data are categorized into two classes: 
 - __C+ class:__ Patch sequences and S/N curves that contain exoplanet signal.
 - __C- class:__ Patch sequences and S/N curves that contain just noise (no exoplanet).

 ![C+ and C- patch sequences](images/sequences.png)
 *Figure 2: Example of C+ (injected planet) and C- (no injection, just noise) patch sequences. Credit: Cantero et al. 2023*



#### 1.1. How C+ and C- classes are generated?

These samples are generated from the same ADI cube in which we aim to search for new planetary candidates:

- __C+ class:__ A C+ patch sequence is generated through the following steps:
  
  >__(1) Fake companion injection:__ The stellar PSF is injected at a specific location within a concentric annuli in the ADI cube. The flux of this injection is sampled from a pre-defined range to simulate various S/N levels.
  
  >__(2) PSF subtraction:__ After injection, the annular PCA algorithm is applied (choosing a number of principal components) to remove speckle noise, revealing the injected exoplanet in the residual image. 
  
  >__(3) Patch creation:__ A square patch is cropped around the injection in the residual image.
  
  >__(4) Sequence creation:__ Steps (2) + (3) are repeated across various principal components. This finally generates a sequence of patches that track the planet’s signal across the PCA space.

  Similarly, the S/N curve is generated through the same steps but instead of cropping the patch in (3), we measure the S/N of the central pixel. 

   ![Generation of a C+ sequence](images/injection.png)
 *Figure 3: Illustration of the generation process of a C+ sequence. Credit: Cantero et al. 2023*

- __C- class:__ The C- class is generated in the same way as the C+ class, except there is no planet injection. Patches and S/N curves are created using only the noise present in the images.


#### 1.2. Working in Noise Regimes:
The process of generating C+ and C- samples (a training set) is repeated thousands of times across different concentric annuli within the ADI residual image. These annuli are grouped into noise regimes, which are areas that share similar noise characteristics. NA-SODINN creates a separate training set for each noise regime, so the number of training sets depends on how many noise regimes are identified.

To identify these noise regimes, NA-SODINN uses a novel technique called PCA-pmaps, which helps the model recognize where different types of noise dominate in the image. By training separately on each noise regime, the model can adapt better to different noise environments. Please, see [Cantero et al. 2023](https://doi.org/10.1051/0004-6361/202346085) for more information about noise regimes in NA-SODINN.

#### 1.3. Data augmentation: 
Note that the number of C- samples that can be generated from an ADI cube is directly limited by the number of pixels in the image field-of-view. Unlike C+ samples, where you can inject companions with varying fluxes at the same pixel and generate multiple samples, each pixel in the C- class provides only one sample. This is a constraint to consider, especially for deep learning, where the size of the dataset is crucial for avoiding underfitting and overfitting. Furthermore, because NA-SODINN operates within noise regimes, the size of each training set is further limited by the size of the noise regime itself. This is where data augmentation becomes essential. By augmenting the C- class through sequence averages, rotations and shifts, we can overcome these limitations and ensure that the dataset remains sufficiently large for effective training.


---
### 2. The model architecture
The NA-SODINN network architecture is composed of two concatenated convolutional blocks. 

- The first block contains a convolutional-LSTM ([Shi et al. 2015](https://papers.nips.cc/paper_files/paper/2015/hash/07563a3fe3bbe7e3ba84431ad9d055af-Abstract.html)) layer, hyperbolic tangent activation function, followed by a spatial 3D dropout ([Srivastava et al. 2014](https://jmlr.org/papers/v15/srivastava14a.html)) and a MaxPooling-3D (Boureau et al. 2010).
- The second block contains the same except that it now has more kernels.

These first two blocks extract the feature maps of patch sequences. After that, they are flattened, concatenated with their respective S/N curves, and sent to a
fully connected dense layer. Then, a rectifier linear unit (ReLU, Nair & Hinton 2010) is applied to the output of this layer followed by a dropout regularization layer. Finally, the output layer of the network consists of a sigmoid unit.

The network weights are initialized randomly using a Xavier uniform initializer, and are learned by back-propagation with a __binary cross-entropy__ cost function.


---
### 3. The inference process
Once the models for each noise regime are trained, NA-SODINN begins the search for potential planetary candidates.

The output of the process is a __confidence map__ (Fig.4). This map has the same layout as the original high-contrast image, but instead of displaying brightness or intensity, each pixel is assigned a score ranging from 0 to 1. This score represents the model’s confidence that an exoplanet signal is present at that specific location:

- A score close to 0 means the model has low confidence that an exoplanet is present at that pixel.
- A score close to 1 means the model has high confidence that an exoplanet signal is likely present at that pixel.

The confidence score for each pixel is calculated based on the patch sequence and S/N curve extracted from that pixel in the ADI sequence.

> But wait, is not there a risk of the model just recognizing the same noise patterns from the training data? Would not this limit its ability to generalize to new, unseen data?
That’s a great question! You’re right to be concerned, but as mentioned before, NA-SODINN relies on data augmentation. When creating the C- class (noise samples) for training, we do not use the exact noise patterns from the ADI sequence. Instead, we apply augmentation techniques such as rotation, shifting, and averaging. This creates synthetic noise samples that maintain the same noise distribution but are different from the original data, helping the model generalize better. In other words, the inference samples used to generate the confidence map are not used for the training. 

NA-SODINN applies each trained model to its corresponding noise regime, generating a confidence map specific to that regime. Finally, the individual maps from all noise regimes are combined into a single, comprehensive final detection map that highlights potential planetary signals across the entire image field-of-view.

 ![NA-SODINN confidence map](images/detmap.png)
 *Figure 4: Example of a NA-SODINN confidence map and its thresholded maps. Credit: Cantero et al. 2023*

This confidence map provides an intuitive way to identify regions where NA-SODINN believes exoplanets might be, helping to guide further investigation.

---
### 4. From confidence scores to detections
The scores of a confidence map are not calibrated probabilities. A score of 0.55 can belong to a real companion at one separation and to a bright speckle at another, so a single threshold chosen by eye is not a reliable detection rule. NA-SODINN therefore selects one threshold per annulus from injection-recovery experiments ([Cantero et al. 2026](https://doi.org/10.1051/0004-6361/202660463)):

1. After scoring an annulus, a set of synthetic cubes is built by injecting two fake companions with random fluxes and positions in that annulus.
2. Each synthetic cube is scored again in the annulus, and true positives, false positives and false negatives are counted over a dense grid of thresholds.
3. This gives one F1-score curve per synthetic cube. The curves are averaged, and the threshold at the maximum of the mean curve is kept for that annulus.

The thresholds of all the annuli form a __threshold map__. Applying it to the confidence map gives the __F1 map__, a binary detection map (`thrmap_f1` in the outputs).

---
### 5. Contrast curves
Since a confidence map has no flux or S/N units, the usual 5σ contrast curve does not apply. The detection limit is instead defined by completeness. At each separation, 20 fake companions are injected at different azimuths and their flux is adjusted until the requested fraction of them (95 % in the F150 paper) is recovered in the binary detection map. This is the slowest part of the pipeline and it is switched on with `estimate_contrast=True`.

---
## Installation

NA-SODINN needs Python 3.10 or 3.11. It was last tested with Python 3.10, TensorFlow 2.19, Keras 3.9, PyTorch 2.5 and VIP 1.6.5.

The ConvLSTM model comes in two implementations with the same architecture, optimizer and early stopping, one in TensorFlow/Keras (`nasodinn/trainer_tf.py`, the default) and one in PyTorch (`nasodinn/trainer_torch.py`). Only the library of the backend you use needs to be installed. For PyTorch, `pip install -e .[pytorch]` (or `pip install torch`) and set `backend='pytorch'` in `nasodinn`. The trained models are saved as `.keras` or `.pt` files and are loaded back with `load_trained_model`.

The data-driven parts (noise regimes, injections, annular PCA, patches and S/N curves) run on CPU with multiprocessing (`nproc` cores). The training of the ConvLSTM model and the inference run on the GPU when the backend finds one (CUDA on a cluster, [`tensorflow-metal`](https://developer.apple.com/metal/tensorflow-plugin/) or MPS on Apple silicon), otherwise on CPU. The detected devices are printed at the start when `verbose=True`.

```bash
git clone https://github.com/kanti92/NA-SODINN.git
cd NA-SODINN
pip install -r requirements.txt
pip install -e .
```

## Usage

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
| `Models/` | one trained model per noise regime (Keras format) |
| `Detection_map/` | confidence map (`detmap`), threshold map and F1 map (`thrmap_f1`), F1 curves, optimal thresholds, S/N maps |
| `report.txt` | the parameters of the run |

The steps can also be called one by one (`estimate_noise_regimes`, `generate_training`, `train_model`, `predict_detmap`, `threshold_detmap`), as done in the tutorial.

The samples of each annulus are split into training and validation before the data augmentation, so that no augmented sample shares its parents between the two sets. The model kept after training is the one of the epoch with the best validation accuracy.

Processing one ADI sequence in one band typically takes 10 to 30 hours on 12 CPU cores. It depends mainly on the number of frames and on the contrast curve, which is the slowest step.

### Running on a cluster
`launch_nasodinn.py` submits one SLURM job per band through [DAWGZ](https://github.com/francois-rozet/dawgz) for SPHERE data from the High-Contrast Data Centre (IRDIS H2-H3 or IFS). It carries the settings of the F150 reprocessing.

```bash
pip install dawgz
python launch_nasodinn.py --dir-cube /path/to/target --save-dir /path/to/results --partition batch --cpus 12
python launch_nasodinn.py --dir-cube /path/to/target --save-dir /path/to/results --partition gpu --cpus 12 --gpus 1
```

## Jupyter notebook tutorial
[`tutorial/tutorial.ipynb`](tutorial/tutorial.ipynb) runs the pipeline step by step (noise regimes, training set, training, confidence map, F1 thresholds) on a small ADI sequence from the [Exoplanet Imaging Data Challenge](https://exoplanet-imaging-challenge.github.io/) shipped in the `tutorial/` folder (228 frames of 160 x 160 pixels, with the off-axis PSF, the derotation angles and the pixel scale). The settings are reduced so that it runs in about 15 minutes on a laptop with 6 cores.

## Repository layout

| File | Role |
|---|---|
| `nasodinn/main.py` | the `nasodinn` class, which chains the steps below (`run`) or exposes them one by one |
| `nasodinn/estimator_regimes.py` | noise-regime estimation with PCA-pmaps (normality tests on rolling annuli across the PCA space) |
| `nasodinn/estimator_fluxes.py` | flux range of the fake companions of each annulus for a target S/N range |
| `nasodinn/generator.py` | training set, injections, patch sequences, S/N curves and data augmentation |
| `nasodinn/trainer_tf.py` | the ConvLSTM network and its training in TensorFlow/Keras (default backend) |
| `nasodinn/trainer_torch.py` | the same network and training in PyTorch (`backend='pytorch'`) |
| `nasodinn/predictor.py` | inference over the field of view and confidence map |
| `nasodinn/thresholder.py` | F1-score detection thresholds per annulus and binary detection map |
| `nasodinn/contrast.py` | completeness-based contrast curves |
| `nasodinn/utils.py` | FITS I/O, cropping, S/N, plotting helpers |
| `launch_nasodinn.py` | SLURM launcher with the settings of the F150 reprocessing |
| `tutorial/` | notebook and example data |
| `tests/` | pytest suite (utilities, both trainers, input validation) run by the GitHub Actions workflow |

## Development

The package has a test suite in `tests/` based on pytest. The tests run on small synthetic data (a random ADI cube with a Gaussian PSF and random patch sequences), so they take about one minute and need no data file. They cover the utilities (PSF fitting, normalization, residual cubes and annulus sampling, with the sequential and parallel paths compared), the two trainers (training, prediction ranges, saving and reloading of the models, the equivalence of the custom 3D pooling with PyTorch's, the parameter count of the PyTorch model against the Keras one) and the validation of the inputs of the `nasodinn` class.

```bash
pip install -e .[pytorch,dev]
ruff check .      # linter (syntax errors, undefined names, unused imports)
pytest -q         # test suite
```

The same two commands run in GitHub Actions ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) on Python 3.10 and 3.11 for every push to `main` and every pull request, so a contribution is checked before it is reviewed. On macOS, TensorFlow and PyTorch load two copies of the OpenMP runtime and cannot be imported in the same process, so the trainer tests are run there in two separate pytest invocations (`pytest tests/test_trainer_tf.py` and `pytest tests/test_trainer_torch.py`).

## Citation
If you use NA-SODINN, please cite both papers:

```bibtex
@article{Cantero2023,
  author  = {{Cantero}, C. and {Absil}, O. and {Dahlqvist}, C.-H. and {Van Droogenbroeck}, M.},
  title   = {NA-SODINN: A deep learning algorithm for exoplanet image detection based on residual noise regimes},
  journal = {A\&A},
  year    = {2023},
  volume  = {680},
  pages   = {A86},
  doi     = {10.1051/0004-6361/202346085}
}

@article{Cantero2026,
  author  = {{Cantero}, C. and {Sabalbal}, M. and {Absil}, O. and {Van Droogenbroeck}, M. and {S{\'e}gransan}, D. and {Delorme}, P.},
  title   = {New substellar candidates identified through deep learning in the F150 sample of the large-scale SHINE direct imaging survey},
  journal = {A\&A},
  year    = {2026},
  volume  = {714},
  pages   = {A259},
  doi     = {10.1051/0004-6361/202660463}
}
```

## References

1. C. Cantero, O. Absil, C.-H. Dahlqvist and M. Van Droogenbroeck. "NA-SODINN: A deep learning algorithm for exoplanet image detection based on residual noise regimes" A&A, 680, A86, 2023. DOI: [10.1051/0004-6361/202346085](https://doi.org/10.1051/0004-6361/202346085)
2. C. Cantero, M. Sabalbal, O. Absil, M. Van Droogenbroeck, D. Ségransan and P. Delorme. "New substellar candidates identified through deep learning in the F150 sample of the large-scale SHINE direct imaging survey" A&A, 714, A259, 2026. DOI: [10.1051/0004-6361/202660463](https://doi.org/10.1051/0004-6361/202660463)
3. C. Marois, D. Lafreniere, R. Doyon, B. Macintosh, D. Nadeau. "Angular Differential Imaging: A Powerful High‐Contrast Imaging Technique" AJ, 641, 556-564, 2006. DOI: [10.1086/500401](https://iopscience.iop.org/article/10.1086/500401)
4. C. A. Gomez Gonzalez, O. Absil, and M. Van Droogenbroeck. "Supervised detection of exoplanets in high-contrast imaging sequences" A&A, 613, A71, 2018. DOI: [10.1051/0004-6361/201731961](https://doi.org/10.1051/0004-6361/201731961)
5. X. Shi, Z. Chen, H. Wang, D.-Y. Yeung, W.-K. Wong, W.-C. Woo. "Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting" NeurIPS, 1, 802-810, 2015. [Proceedings](https://papers.nips.cc/paper_files/paper/2015/hash/07563a3fe3bbe7e3ba84431ad9d055af-Abstract.html)
6. N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov. "Dropout: A Simple Way to Prevent Neural Networks from Overfitting" JMLR, 15, 1929-1958, 2014. [JMLR](https://jmlr.org/papers/v15/srivastava14a.html)
7. Y.-L. Boureau, J. Ponce, and Y. LeCun 2010. "A theoretical analysis of feature pooling in visual recognition" ICML, 111–118.
