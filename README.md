# NA-SODINN  [(Cantero et al. 2023)](https://doi.org/10.1051/0004-6361/202346085)

NA-SODINN is a deep learning algorithm designed for detecting exoplanets in high-contrast imaging (HCI) data, specifically optimized for Angular Differential Imaging (ADI). While it currently focuses on ADI data, there is potential for future applications in other Differential Imaging (DI) techniques, such as Spectral DI or Star Reference DI.

## 1. Description of the algorithm
NA-SODINN's main objective is to distinguish between residual noise and exoplanet signatures in ADI-PCA residual images. By learning this distinction, it aims to outperform traditional methods like signal-to-noise (S/N) maps or manual inspections, improving the detection of planetary candidates and enhancing detection limits.

---
### 1.1. The training set
 NA-SODINN relies on two types of data structures for training the detection model: patch sequences (3D) and S/N curves (2D). As a binary classifier, NA-SODINN generates two classes of these data structures: patch sequences and S/N curves that contain exoplanet signal, and those consisting only of image noise. These classes are hereafter referred to as C+ (with exoplanet signature) and C- (without) sequences. 

![Alt text](relative/path/to/image.png)

#### But how these classes are created?

- __C+ class:__ Each patch in a C+ sequence is generated through the following three steps:
  
  (1) Fake companion injection: A stellar PSF is injected at a specific location within a concentric annulus in the ADI sequence. The flux of this injection is sampled from a pre-defined range to simulate various S/N levels.
  
  (2) PSF subtraction: After injection, the annular PCA algorithm is applied to remove speckle noise, revealing the injected exoplanet.
  
  (3) Patch creation: A square patch is cropped around the injection in the residual image. This process is repeated across various PCA principal components, generating a sequence of patches that track the planet’s signal across noise-reduction levels.

  Similarly, the S/N curve tracks the signal-to-noise evolution of the injected planet as the number of principal components (K) increases.

- __C- class:__ The C- class is generated in the same way as the C+ class, except there is no planet injection. Patches and S/N curves are created using only the noise present in the images.

This process is repeated thousands of times across different annuli of the ADI cube to form a robust training dataset.

Important note: One of the fingerprints of NA-SODINN is that it works in noise regimes. This means that it generates as many training sets as noise regimes identified in the ADI-PCA processed frame field-of-view. The identification of these noise regimes is based on a novel technique, named PCA-pmaps, which allows to estimate the distance from the star in the ADI-PCA residual frame from which background noise starts to dominate over residual speckle noise. Please, see [(Cantero et al. 2023)](https://doi.org/10.1051/0004-6361/202346085) for more information about noise regimes in NA-SODINN.

> It is important to note that the training set is generated from the same ADI sequence in which we search for new planetary candidates. We later explain this in more detail.



---
### 1.2. The model architecture
The NA-SODINN network architecture is composed of two concatenated convolutional blocks. 
- The first block contains a convolutional-LSTM (Shi et al. 2015) layer with 40 filters and a hyperbolic tangent activation function, and kernel and stride size
of (1,1), followed by a spatial 3D dropout (Srivastava et al. 2014) and a MaxPooling-3D (Boureau et al. 2010).
- The second block contains the same except that it now has 80 filters, and kernel and stride size of (2,2).

These first two blocks extract the feature maps, capturing all spatio-temporal correlations between pixels of C+ and C- sequences. After that, they are flattened and sent to a
fully connected dense layer of 128 hidden units. Then, a rectifier linear unit (ReLU, Nair & Hinton 2010) is applied to the output of this layer followed by a dropout regularization layer. Finally, the output layer of the network consists of a sigmoid unit, which provides a normalized value between 0 and 1. 

This value is usually referred as a "probability", however, it is known in computer vision that the output of a deep learning architecture normalized between 0 and 1 with classical activation functions (e.g. the sigmoid function) tends to be more binary, and therefore, it cannot be interpreted as a real probability. For this reason, from now on,
we refer to this output score as the model confidence. 

The network weights are initialized randomly using a Xavier uniform initializer, and are learned by back-propagation with a binary cross-entropy cost function.

---
### 1.3. The training process
As we previously explained, NA-SODINN generates as many training sets (C+ and C- samples) as there are noise regimes identified. Consequently, it also trains a separate detection model for each noise regime. For instance, if NA-SODINN identifies two noise regimes in the final ADI-PCA processed frame—such as speckle- and background-dominated regions—it will train two distinct neural networks, one for each regime, using their respective training sets. This stratified approach improves training by tailoring weight optimization to the specific noise distribution, making the model more robust in distinguishing between planetary signals and noise.

---
### 1.4. The inference: detection map
After training separate models for each noise regime, it’s time to search for potential planetary candidates!

NA-SODINN generates what is called a confidence map (or detection map). Each pixel in this map is assigned a score that reflects the model's confidence that a planetary signal is present at that specific pixel (x, y). These scores are based on the patch sequences and S/N curves extracted from the same ADI sequence used to create the training sets.

NA-SODINN applies the trained model for each noise regime to generate detection maps specific to that regime. For example, if a noise regime represents a speckle-dominated area, the model trained on that regime will create a detection map for it. After generating maps for all noise regimes, NA-SODINN combines them into one final detection map.

---
> Now, you might be wondering: If the model is applied to the same ADI sequence from which the training data was generated, is not there a risk that the model will simply recognize the same noise patterns (C- samples) it saw during training? Doesn’t this limit the model’s ability to generalize to new, unseen data?

> Good question! You are right to be concerned, but there is an important detail: when we create the C- class for the training set, we apply a data augmentation strategy. This means we do not use the exact same noise samples in training that exist in the ADI sequence. Instead, we augment the data by rotating, averaging, and shifting the C- samples. This process generates new, synthetic C- samples that still follow the same noise distribution but are not identical to the original data.

> Why do we need this? The number of C- samples that can be generated from an ADI sequence is limited by the number of pixels. Unlike C+ samples, where you can inject companions with varying fluxes at the same pixel and generate multiple samples, each pixel in the C- class provides only one sample. This is a constraint to consider, especially for deep learning, where the size of the dataset is crucial for training. Furthermore, because NA-SODINN operates within noise regimes, the size of each training set is further limited by the size of the noise regime itself. This is where data augmentation becomes essential. By augmenting the C- class, we can overcome these limitations and ensure that the dataset remains sufficiently large for effective training.




## 2. Jupyter notebook tutorial
One tutorial, in the form of Jupyter notebook, showcasing NA-SODINN's usage is available in the tutorial folder. 


## 3. Installation

## 4. References

1. C.Cantero, O. Absil, C.-H. Dahlqvist and M. Van Droogenbroeck. "NA-SODINN: A deep learning algorithm for exoplanet image detection based on residual noise regimes" A&A, 680, 24, 2023. DOI: [10.1051/0004-6361](	https://doi.org/10.1051/0004-6361/202346085) 
