# NA-SODINN

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19-orange.svg)](https://www.tensorflow.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)](https://pytorch.org/)
[![tests](https://github.com/kanti92/NA-SODINN/actions/workflows/tests.yml/badge.svg)](https://github.com/kanti92/NA-SODINN/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![A&A 2023](https://img.shields.io/badge/A%26A%202023-10.1051%2F0004--6361%2F202346085-8A2BE2.svg)](https://doi.org/10.1051/0004-6361/202346085)
[![A&A 2026](https://img.shields.io/badge/A%26A%202026-10.1051%2F0004--6361%2F202660463-8A2BE2.svg)](https://doi.org/10.1051/0004-6361/202660463)

NA-SODINN is a supervised deep-learning detector of faint point sources in image sequences dominated by structured noise, built to find exoplanets in high-contrast imaging. It is described in two peer-reviewed papers. [Cantero et al. 2023](https://doi.org/10.1051/0004-6361/202346085) introduces the method and benchmarks it on the [Exoplanet Imaging Data Challenge](https://exoplanet-imaging-challenge.github.io/), and [Cantero et al. 2026](https://doi.org/10.1051/0004-6361/202660463) applies it to 150 stars of the SPHERE/SHINE survey. This repository holds the code of the second paper.

The summary below walks through the training data, the model, the inference and the published results, and [docs/background.md](docs/background.md) gives the astronomical context and the method step by step.

## Summary

- **THE TASK.** To directly image exoplanets, a large ground-based telescope is equipped with a coronagraph instrument to take images of a star. These images are called coronagraphic frames and, as observed in Fig. 1, are dominated by speckle noise, a pattern of starlight scattered by atmospheric and instrumental aberrations. Speckles have the same size and shape as a planet and can be many orders of magnitude brighter, preventing the detection of the planet.

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/telescope_observation_dark.gif">
    <img alt="A large telescope points at a star, its light goes through a coronagraph to a camera and one simulated image comes out, with the star at the centre, the speckle noise, starlight scattered by the optics with the same size and shape as a planet, and a faint planet hidden in the noise" src="docs/figures/telescope_observation.gif">
  </picture>

  <p align="center"><sub><b>Figure 1</b> &nbsp;·&nbsp; <i>A telescope pointed at a star and one simulated image taken through its coronagraph, with the speckle noise and a planet</i></sub></p>

  To help separate speckles from real planets, the star is not photographed just once. Instead, many coronagraphic frames of it are taken over one night, forming an image sequence, with an observing strategy called **angular differential imaging** (ADI, [Marois et al. 2006](https://doi.org/10.1086/500401)). With this strategy, the image sequence is recorded in such a way that the speckles stay in the same place in every frame and only change in brightness, while a planet slowly moves around the star from one frame to the next (Fig. 2a). **In video terms, the speckles are an almost static background and the planet is the only moving object.** This difference is what makes the planet findable. But first, the speckle noise needs to be modeled and removed from each frame of the sequence. Many algorithms exist for this modeling and subtraction, including my own new deep-learning approach, [SpeckleNet](https://github.com/kanti92/SpeckleNet-core), still in development. However, the most widely used is principal component analysis (PCA). PCA builds a model of the speckles in each frame (Fig. 2b), and subtracting it removes most of the speckles while keeping part of the planet (Fig. 2c). The frames are then rotated so the planet lines up (Fig. 2d) and averaged into the post-processed frame (Fig. 2e). Some speckles still survive, since they change too quickly for the model to follow, and a more detailed model removes more of the planet too. The task is therefore to decide, in the post-processed frame, which bright spots are planets and which are surviving speckles.

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/adi_post_dark.gif">
    <img alt="Angular differential imaging of the simulated sequence, the raw cube with the planet moving along an arc and the speckles fixed, the PCA speckle model, the residuals, the residuals rotated back so that the planet lines up, and their average as the post-processed frame" src="docs/figures/adi_post.gif">
  </picture>

  <p align="center"><sub><b>Figure 2</b> &nbsp;·&nbsp; <i>Angular differential imaging of the sequence. (a) Raw cube, the planet (circle) moves and the speckles (squares) stay in place. (b) PCA speckle model. (c) Residuals. (d) Residuals rotated back. (e) Post-processed frame</i></sub></p>

- **WHY THE BASELINE FAILS.** This detection task is usually done with a fixed threshold, most often 5σ, on the signal-to-noise (S/N) map of the post-processed frame, where each pixel is compared with the noise at the same distance from the star, or by inspecting the post-processed frame by eye and taking the brightest spots as candidates, a judgement that follows the same logic. The 5σ threshold assumes that the residual noise is Gaussian, an assumption that has long been debated ([Mawet et al. 2014](https://doi.org/10.1088/0004-637X/792/2/97)), since it does not hold close to the star, where the speckles still dominate. There, a fixed threshold either misses faint planets or flags speckles as planets.

- **DETECTION AS CLASSIFICATION.** Instead, NA-SODINN tackles detection as a supervised binary classification problem, where it learns to classify every pixel of the post-processed frame (Fig. 2e) as planet or noise. Three ideas make this work.
  1. **The input.** In a single post-processed frame, a faint planet and a speckle can still look the same. But the frame changes with k, the number of principal components, the hyperparameter that PCA uses to model the speckle noise (Fig. 2b). To build the training set, NA-SODINN computes the post-processed frame of the same image sequence for many values of k (Fig. 3a), and cuts a small patch around the pixel in each one. One sample is this sequence of patches, plus the S/N of the pixel at each k. It is like a small video, with k playing the role of time.
  2. **Why it works.** Along k, the two classes behave differently. A planet keeps its shape, and its S/N first rises and then falls. A speckle changes shape and fades (Fig. 3b, c).
  3. **The labels.** There are too few real planets to train on, so both classes are built from the observation itself. Positive samples (C+) are fake planets injected into the raw image sequence before PCA, at random positions and brightnesses, so they are processed exactly like a real planet. Negative samples (C−) are built from the noise of the same sequence. Processing it with the rotation reversed smears out any real planet and leaves only noise, and each C− sample averages several of these noise sequences, then rotates and shifts the result. A C− sample therefore looks like the noise of the observation without being any of its real pixels.

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/training_set_dark.gif">
    <img alt="The same simulated observation processed with k = 1 to 30 principal components, the post-processed frame for each k, the patch sequences of the planet and of two speckles along k, and their S/N curves" src="docs/figures/training_set.gif">
  </picture>

  <p align="center"><sub><b>Figure 3</b> &nbsp;·&nbsp; <i>Training set, built along the number of principal components k. (a) Post-processed frame for each k, a fake planet (circle) and two speckles (squares). (b) Their patches along k, then sorted into the two classes of the training set, C+ for the fake planet and C− for the speckles, each sample a patch sequence with its S/N curve. (c) Their S/N along k</i></sub></p>

- **A CONVLSTM CLASSIFIER.** Each training sample is a short video, a sequence of small images along k, so the network has to read both what each patch looks like and how it changes from one k to the next. A convolutional LSTM does both at once. Its convolutions look at the spatial pattern of each patch, the shape of a point source or of a speckle, and its recurrent memory carries what it has seen from one k to the next, so it learns how that pattern evolves. The features of the ConvLSTM are then joined to the S/N curve and passed to a small dense layer with a sigmoid output, a confidence between 0 and 1. During training, this confidence is compared with the label, 1 for a planet and 0 for noise, through a binary cross-entropy loss (Fig. 4).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/model_training_dark.gif">
  <img alt="The network drawn layer by layer with the activations of one training sample, input patch sequence, two ConvLSTM blocks with max-pooling, flatten, concatenation with the S/N curve, dense layer and sigmoid confidence compared with the label through the binary cross-entropy loss and backpropagation, from random weights to the trained model" src="docs/figures/model_training.gif">
</picture>

<p align="center"><sub><b>Figure 4</b> &nbsp;·&nbsp; <i>Training, one sample through the network from random weights to the trained model (for the illustration, the confidence values after epoch 0 are schematic)</i></sub></p>

- **INFERENCE.** Once NA-SODINN is trained, it is applied to the same ADI image sequence as it was observed, with no injection and no mixing of the noise. For every pixel of the post-processed frame, it builds the same input as in training, the sequence of patches along k and the S/N curve, and returns its confidence that the pixel belongs to the planet class C+, a value between 0 and 1. Writing each confidence at its pixel turns the post-processed frame into a confidence map, where a planet stands out as a bright spot and the speckles stay dark (Fig. 5). **Training and inference therefore use the same image sequence, with no need for a large archive of other data, but never the same samples.** The network learns from fake planets and from mixtures of the noise, and only at inference does it see the real pixels.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/inference_cube_dark.gif">
  <img alt="Inference, each pixel of the post-processed frame passed through the trained model as a patch sequence and S/N curve, its confidence between 0 and 1 written at its place in the confidence map, pixel by pixel and annulus by annulus" src="docs/figures/inference_cube.gif">
</picture>

<p align="center"><sub><b>Figure 5</b> &nbsp;·&nbsp; <i>Inference, the confidence map pixel by pixel</i></sub></p>

- **THRESHOLD CALIBRATION.** The confidence is not a calibrated probability, so cutting it at 0.5 is not a reliable way to decide what is a planet. The cut is instead set from the data. Fake planets are injected again at known positions, the trained network scores them, and the kept threshold is the one that best balances planets found against false alarms, measured by the F1-score. Since the noise changes with the distance to the star, this is done separately in each annulus around it. The pixels above the threshold of their annulus form the binary detection map (Fig. 6), where the three planets injected in this demonstration are circled.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/thresholds_f1_dark.gif">
  <img alt="Threshold calibration, for every annulus the F1-score of injection-recovery experiments against the threshold, the threshold that maximises it, and the binary detection map built annulus by annulus, with the three injected planets circled at the end" src="docs/figures/thresholds_f1.gif">
</picture>

<p align="center"><sub><b>Figure 6</b> &nbsp;·&nbsp; <i>Threshold calibration, one F1-optimal threshold per annulus and the detection map (for the illustration, the thresholds of the annuli at 2, 4 and 5 λ/D were raised by hand to remove the false positives of this small demonstration model)</i></sub></p>

- **RESULTS.** NA-SODINN was first tested on fake planets injected into a SPHERE image sequence, against its predecessor SODINN and annular PCA. At every distance from the star, it finds more planets for the same number of false alarms (Fig. 7a). On the first [Exoplanet Imaging Data Challenge](https://exoplanet-imaging-challenge.github.io/), a community benchmark of detection algorithms on data from three instruments, it ranks first or second in each of the three scores (Fig. 7b). It was then applied to 150 stars observed with SPHERE on ESO's Very Large Telescope. It recovers all the known companions of the sample, such as the three planets of HR 8799 (Fig. 8a), and reports 13 new substellar candidates, among which one around the young star Smethells 20 remains a strong target for follow-up (Fig. 8b).

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/published_2023_dark.png">
    <img alt="Published results of NA-SODINN. Top, ROC curves (true positive rate against mean number of false positives) at three distances from the star in one SPHERE sequence, NA-SODINN above SODINN, two hybrid SODINN models and annular PCA. Bottom, rankings of the Exoplanet Imaging Data Challenge by F1-score, AUC of the TPR and AUC of the FDR." src="docs/figures/published_2023.png">
  </picture>

  <p align="center"><sub><b>Figure 7</b> &nbsp;·&nbsp; <i>Published results of <a href="https://doi.org/10.1051/0004-6361/202346085">Cantero et al. 2023</a>. (a) Planets found (true positive rate) against false alarms, at three distances from the star. (b) Rankings of the first Exoplanet Imaging Data Challenge, scores added over its three instruments</i></sub></p>

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/published_2026_conf_dark.png">
    <img alt="Published results of NA-SODINN on 150 SPHERE stars. Confidence maps in the H2 and H3 bands, for HR 8799 with its three planets c, d and e, and for Smethells 20 with its three new candidates." src="docs/figures/published_2026_conf.png">
  </picture>

  <p align="center"><sub><b>Figure 8</b> &nbsp;·&nbsp; <i>Published results of <a href="https://doi.org/10.1051/0004-6361/202660463">Cantero et al. 2026</a>. Confidence maps in the H2 and H3 bands. (a) The known planets of HR 8799. (b) The new candidates around Smethells 20</i></sub></p>

## Deep learning overview

- **Problem.** Supervised detection of faint point sources in image sequences with structured, non-Gaussian noise, framed as pixel-wise binary classification. Labels are created by injecting synthetic sources into the data to be analysed, so the model is trained on the noise of the very observation it is applied to.
- **Data.** Patch sequences along the PCA axis (one patch per number of principal components) and S/N curves, generated per annulus with multiprocessing. Train and validation sets are split before the augmentation (rotations, shifts, averages), so that no augmented sample shares its parents across the two sets. Classes are balanced, and the field is split into noise regimes with a normality-test analysis (PCA-pmaps).
- **Model.** Two ConvLSTM blocks with spatial 3D dropout and 3D max-pooling, concatenated with the S/N curve, then a dense layer and a sigmoid output (about 340 000 parameters for 15 patches of 8 × 8 px, k = 2, 4, …, 30 as in the quickstart). The same network is implemented in TensorFlow/Keras and in PyTorch, with matching parameter counts.
- **Training.** Binary cross-entropy, Adam with exponential learning-rate decay, early stopping on the validation accuracy with the best weights restored, one model per noise regime, seeded runs.
- **Evaluation.** Detection thresholds per annulus that maximise the F1-score in injection–recovery experiments, and completeness-based contrast curves. The ROC curves against SODINN and annular PCA and the ranking metrics of the Exoplanet Imaging Data Challenge are those of the papers.
- **Engineering.** A pip-installable package, a pytest suite on synthetic data run by GitHub Actions on Python 3.10 and 3.11, a SLURM launcher for clusters, and a tutorial notebook on a public sequence.

## Quickstart

NA-SODINN needs Python 3.10 or 3.11. It was last tested with Python 3.10, TensorFlow 2.19, Keras 3.9, PyTorch 2.5 and VIP 1.6.5.

```bash
git clone https://github.com/kanti92/NA-SODINN.git
cd NA-SODINN
pip install -r requirements.txt
pip install -e .              # or pip install -e .[pytorch] for the PyTorch backend
```

The inputs are an ADI cube, its derotation angles, the normalized off-axis PSF and the pixel scale.

```python
from nasodinn import nasodinn

ns = nasodinn(cube, angles, psfn, pxscale, psf=psf,
              pc_range=[2, 32, 2], snr_range=[2, 4],
              apply_threshold=True, backend='pytorch',
              seed=0, foldername='results/my_target', nproc=12)
ns.run()
```

[`tutorial/tutorial.ipynb`](tutorial/tutorial.ipynb) runs the pipeline step by step on a public sequence of the data challenge, shipped in the `tutorial/` folder, in about 15 minutes on a laptop. [docs/usage.md](docs/usage.md) describes the backends and devices, the outputs, the step-by-step interface and the SLURM launcher.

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
| `tutorial/` | notebook and example data (a public sequence of the Exoplanet Imaging Data Challenge) |
| `docs/` | [background](docs/background.md), [usage](docs/usage.md), the README figures and the scripts that make them |
| `tests/` | pytest suite (utilities, both trainers, input validation) run by the GitHub Actions workflow |

## Development

The package has a test suite in `tests/` based on pytest. The tests run on small synthetic data (a random ADI cube with a Gaussian PSF and random patch sequences), so they take less than a minute and need no data file. They cover the utilities (PSF fitting, normalization, residual cubes and annulus sampling, with the sequential and parallel paths compared), the two trainers (training, prediction ranges, saving and reloading of the models, the equivalence of the custom 3D pooling with PyTorch's, the parameter count of the PyTorch model against the Keras one) and the validation of the inputs of the `nasodinn` class.

```bash
pip install -e .[pytorch,dev]
ruff check .      # linter (syntax errors, undefined names, unused imports)
pytest -q         # test suite
```

The same two commands run in GitHub Actions ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) on Python 3.10 and 3.11 for every push to `main` and every pull request, so a contribution is checked before it is reviewed. On some macOS setups, TensorFlow and PyTorch load two copies of the OpenMP runtime and fail when imported in the same process. If that happens, run the trainer tests in two separate pytest invocations (`pytest tests/test_trainer_tf.py` and `pytest tests/test_trainer_torch.py`).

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
3. C. Marois, D. Lafreniere, R. Doyon, B. Macintosh, D. Nadeau. "Angular Differential Imaging: A Powerful High‐Contrast Imaging Technique" ApJ, 641, 556-564, 2006. DOI: [10.1086/500401](https://iopscience.iop.org/article/10.1086/500401)
4. C. A. Gomez Gonzalez, O. Absil, and M. Van Droogenbroeck. "Supervised detection of exoplanets in high-contrast imaging sequences" A&A, 613, A71, 2018. DOI: [10.1051/0004-6361/201731961](https://doi.org/10.1051/0004-6361/201731961)
5. X. Shi, Z. Chen, H. Wang, D.-Y. Yeung, W.-K. Wong, W.-C. Woo. "Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting" NeurIPS, 1, 802-810, 2015. [Proceedings](https://papers.nips.cc/paper_files/paper/2015/hash/07563a3fe3bbe7e3ba84431ad9d055af-Abstract.html)
6. N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov. "Dropout: A Simple Way to Prevent Neural Networks from Overfitting" JMLR, 15, 1929-1958, 2014. [JMLR](https://jmlr.org/papers/v15/srivastava14a.html)
7. Y.-L. Boureau, J. Ponce, and Y. LeCun 2010. "A theoretical analysis of feature pooling in visual recognition" ICML, 111–118.
8. D. Mawet, J. Milli, Z. Wahhaj, D. Pelat, O. Absil, C. Delacroix, A. Boccaletti, M. Kasper, M. Kenworthy, C. Marois, B. Mennesson and L. Pueyo. "Fundamental limitations of high contrast imaging set by small sample statistics" ApJ, 792, 97, 2014. DOI: [10.1088/0004-637X/792/2/97](https://doi.org/10.1088/0004-637X/792/2/97)
