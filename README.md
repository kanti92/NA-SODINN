# NA-SODINN  [(Cantero et al. 2023)](https://doi.org/10.1051/0004-6361/202346085)

Noise Adaptive (NA-) SODINN is a supervised deep learning algorithm designed for exoplanet detection in the field of high-contrast imaging (HCI). Currently, it is only optimized for detecting planets in angular differential imaging (ADI) data sets. However, there is potential to extend its capabilities to other differential imaging (DI) techniques in the future, such as spectral DI or star reference DI.

## 1. Description of the algorithm
The primary goal of NA-SODINN is to learn how to distinguish between residual noise and exoplanet signatures in ADI-PCA residual images. The core idea is that if the model can effectively differentiate between these two often closely overlapping classes, it will surpass traditional methods, such as S/N maps or manual inspection, in detecting new planetary candidates, ultimately enhancing detection limits.

### 1.1. The training set
 NA-SODINN relies on two types of data structures: patch sequences (3D) and S/N curves (2D). It thus generates two classes of these data structures: patch sequences and S/N curves that contain exoplanet signatures, and patch sequences and S/N curves consisting only of image noise. Hereafter, these classes are referred to as C+ (with exoplanet signature) and C- (without) sequences. 

![Alt text](relative/path/to/image.png)

- __C+ class:__ Each patch in a C+ sequence is generated through the following steps: (1) a fake companion (stellar PSF) is injected into a specific coordinate (x, y) within a given annulus, (2) PSF subtraction is performed using annular PCA, selecting a specific principal component K, and (3) a square patch is cropped around the (x, y) location in the final processed frame. This process is repeated for the same injection while varying the principal component K, creating a sequence that captures the spatial evolution of the injected planet across the PCA space. Similarly, a C+ curve is produced by measuring the S/N of the injection for each principal component K in the C+ sequence.

- __C- class:__ C- sequences and C- curves are generated through the same steps as the C+ class. However, there is no injection this time at the coordinate (x,y).

It is important to remark that this training set is generated from the same ADI sequence where we aim to look for new planetary candidates. Later, we explain better this aspect.

One of the fingerprints of NA-SODINN is that it works in noise regimes: it generates as many training sets as noise regimes identified in the ADI-PCA processed frame field-of-view. The identification of these noise regimes is based on a novel technique, named PCA-pmaps, which allows to estimate the distance from the star in the ADI-PCA residual frame from which background noise starts to dominate over residual speckle noise. Please, see [(Cantero et al. 2023)](https://doi.org/10.1051/0004-6361/202346085) for more information about noise regimes in NA-SODINN.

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

### 1.3. The training process
As we previously explained, NA-SODINN generates as many training sets (C+ and C- samples) as there are noise regimes identified. Consequently, it also trains a separate detection model for each noise regime. For instance, if NA-SODINN identifies two noise regimes in the final ADI-PCA processed frame—such as speckle- and background-dominated regions—it will train two distinct neural networks, one for each regime, using their respective training sets. This stratified approach improves training by tailoring weight optimization to the specific noise distribution, making the model more robust in distinguishing between planetary signals and noise.

### 1.4. The inference: detection map
Once NA-SODINN is trained, it's time to search for potential planetary candidates! 
<span style="color:blue">But wait... where exactly?</span>

<span style="color:red">But wait... where exactly? In the same ADI sequence from which the training sets were generated.

Now, I know what you're probably thinking: _If I use the trained model to classify samples (patch sequences and S/N curves) from the same ADI sequence used to create the training set, isn't there a risk that the model will encounter the same C- samples it saw during training? I guess it does not matter for the C+ class since at the end, you are injecting with different fluxes._

You're absolutely right! But I left out that information on purpose. When we generate the C- class for the training set, we employ a data augmentation strategy (including rotations, averages, and shifts of the C- samples). This allows us to create new C- samples that, in principle, follow the same noise distribution as the originals. Moreover, there’s another reason for using data augmentation on the C- class. These newly generated C- samples are the ones used during training, ensuring the model doesn't overfit to the specific C- samples from the original data. Therefore...</span>

During the inference process, NA-SODINN generates a confidence map (or detection map). Each pixel value in this map represents the score assigned by NA-SODINN to the patch sequence and S/N curves originating from that specific pixel (x, y) in the ADI sequence.


## 2. Jupyter notebook tutorial
One tutorial, in the form of Jupyter notebook, showcasing NA-SODINN's usage is available in the tutorial folder. In order to execute the notebook tutorials.


## 3. Installation

## 4. References

1. C.Cantero, O. Absil, C.-H. Dahlqvist and M. Van Droogenbroeck. "NA-SODINN: A deep learning algorithm for exoplanet image detection based on residual noise regimes" A&A, 680, 24, 2023. DOI: [10.1051/0004-6361](	https://doi.org/10.1051/0004-6361/202346085) 
