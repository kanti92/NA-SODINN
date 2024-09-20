# NA-SODINN

Noise Adaptive (NA) SODINN is a supervised deep learning exoplanet detection algorithm in the field of high contrast imaging (HCI). It is a  binary classifier based on a long-short-term memory (LSTM) convolutional neural network (CNN). Its main task is to learn to distinguish between two classes of patch sequences: sequences that contain the exoplanet signature and sequences with just speckle+background noise. As a supervised technique, this learning process is done through a training set containing thousands of samples for both classes.


![Alt text](relative/path/to/image.png)

that better
captures image noise correlations in ADI-processed frames by identifying noise regimes. The identification of these noise regimes
is based on a novel technique, named PCA-pmaps, which allowed us to estimate the distance from the star in the image from which
background noise started to dominate over residual speckle noise. NA-SODINN was also fed with local discriminators, such as
signal-to-noise ratio (S/N) curves, which complement spatio-temporal feature maps during the model’s training.
