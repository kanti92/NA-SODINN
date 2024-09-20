# NA-SODINN

Noise Adaptive (NA) SODINN is a supervised deep learning exoplanet detection algorithm in the field of high contrast imaging (HCI). By the moment, It is designed to find planets in angular differential imaging (ADI) cubes, but it could be extended to work in other differential imaging techniques. 

It is a  binary classifier based on a long-short-term memory (LSTM) convolutional neural network (CNN) architecture. Its main task is to learn to distinguish between two classes of patch sequences: sequences that contain the exoplanet signature (C+) and sequences with just speckle+background noise (C-). 

![Alt text](relative/path/to/image.png)

As any binary classifier, this learning process is done through fitting a training set that contains thousands of samples for both classes. NA-SODINN generates the training set from its input, an ADI sequence. Similar to SODINN, its predecessor, NA-SODINN generate a C+ patch sequence by injecting a fake companion (stellar PSF) into a 

that better
captures image noise correlations in ADI-processed frames by identifying noise regimes. The identification of these noise regimes
is based on a novel technique, named PCA-pmaps, which allowed us to estimate the distance from the star in the image from which
background noise started to dominate over residual speckle noise. NA-SODINN was also fed with local discriminators, such as
signal-to-noise ratio (S/N) curves, which complement spatio-temporal feature maps during the model’s training.
