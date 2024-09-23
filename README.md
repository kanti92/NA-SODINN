# NA-SODINN  [(Cantero et al. 2023)](https://doi.org/10.1051/0004-6361/202346085)

Noise Adaptive (NA-) SODINN is a supervised deep learning algorithm designed for exoplanet detection in the field of high-contrast imaging (HCI). Currently, it is only optimized for detecting planets in angular differential imaging (ADI) data sets. However, there is potential to extend its capabilities to other differential imaging (DI) techniques in the future, such as spectral DI or star reference DI.

## 1. Description of the algorithm
The primary goal of NA-SODINN is to learn how to distinguish between residual noise and exoplanet signatures in ADI-PCA residual images. The core idea is that if the model can effectively differentiate between these two often closely overlapping classes, it will surpass traditional methods, such as S/N maps or manual inspection, in detecting new planetary candidates, ultimately enhancing detection limits.

---
### 1.1. The training set
 NA-SODINN relies on two types of data structures for training the detection model: patch sequences (3D) and S/N curves (2D). As a binary classifier, NA-SODINN generates two classes of these data structures: patch sequences and S/N curves that contain exoplanet signal, and those consisting only of image noise. These classes are hereafter referred to as C+ (with exoplanet signature) and C- (without) sequences. 

![Alt text](relative/path/to/image.png)

#### But how these classes are created?

- __C+ class:__ Each patch in a C+ sequence is generated through the following three steps:
  
  (1) First, a fake companion (stellar PSF) is injected into a specific coordinate (x, y) within a given concentric annulus in the ADI sequence. The flux of the injection is sampled from a pre-defined flux interval that corresponds to a given S/N range.
  
  (2) After injecting the planet, PSF subtraction is performed using the annular PCA algorithm, which creates a residual image (or processed frame) where speckle image noise has been mostly removed, thus revealing the fake planetary injection in (x,y). Note that to use annular PCA, we need to select the number of principal components (refered to as K). 
  
  (3) Finally, a square patch is cropped around the (x, y) in this residual image, thus creating a smaller square image with the fake planet in the centre.

  These two last steps (applying annular PCA and cropping)  are repeated varying the principal component K. Therefore, for a same injection, this creates a patch sequence that captures the spatial evolution of the injected planet across across different principal components.

  A C+ S/N curve is produced by measuring the S/N of the injection for each principal component K in the C+ sequence. Thus it captures the signal evolution of the injection across the same space versus the noise evolution.  

- __C- class:__ C- sequences and C- curves are generated through the same steps as the C+ class. However, there is no injection this time at the coordinate (x,y).

> It is important to note that the training set is generated from the same ADI sequence in which we search for new planetary candidates. We later explain this in more detail.

One of the fingerprints of NA-SODINN is that it works in noise regimes: it generates as many training sets as noise regimes identified in the ADI-PCA processed frame field-of-view. The identification of these noise regimes is based on a novel technique, named PCA-pmaps, which allows to estimate the distance from the star in the ADI-PCA residual frame from which background noise starts to dominate over residual speckle noise. Please, see [(Cantero et al. 2023)](https://doi.org/10.1051/0004-6361/202346085) for more information about noise regimes in NA-SODINN.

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
