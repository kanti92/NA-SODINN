#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['train']

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
from tensorflow import keras
from sklearn.utils import shuffle
import numpy as np
import time
import datetime


class train:

    """
        Python object for the NA-SODINN exoplanet detection algorithm (Cantero et al. 2023).

        Description
        -----------
        This class is designed to train the NA-SODINN neural network with TensorFlow Keras using the 
        training and validation sets generated in the 'generate' class. It merges the classes, 
        shuffles the samples and reshapes them to be the input of the model architecture. The 
        model kept at the end is the one of the epoch with the best validation accuracy.

        Parameters
        ----------
        mlar_cp_train, mlar_cp_valid : numpy array
            C+ image sequences of the training and validation sets.
        mlar_cm_train, mlar_cm_valid : numpy array
            C- image sequences of the training and validation sets.
        snr_cp_train, snr_cp_valid : numpy array
            C+ S/N curves. The order must be the same as the image sequences.
        snr_cm_train, snr_cm_valid : numpy array
            C- S/N curves. The order must be the same as the image sequences.
        max_epochs : integer
            Maximum number of epochs for the training. Default is 15.
        batch_size : integer
            Batch size for training. Default is 120.
        mindelta : float
            Threshold for a significant improvement in the validation accuracy to avoid early 
            stopping. Default is 0.001.
        patience : integer
            Number of epochs with no improvement in the validation accuracy beyond 'mindelta' before 
            triggering early stopping. Default is 3.
        lrate : float
            Step size at which the optimizer adjusts model weights during each epoch to minimize the 
            loss function. Default is 0.003.
        savemodel : string
            Folder where the trained model is saved (Keras format). False to not save it.
    """

    # Decay of the learning rate along the training
    lr_decay_steps = 10000
    lr_decay_rate  = 0.01


    def __init__(self, pc_range, patch_size_px, max_epochs=15, batch_size=120, 
                 patience=5, mindelta=0.001, lrate=0.003, add_snr=True, 
                 savemodel=False, regime=False, mlar_cp_train=None, mlar_cm_train=None, 
                 snr_cp_train=None, snr_cm_train=None, mlar_cp_valid=None, mlar_cm_valid=None, 
                 snr_cp_valid=None, snr_cm_valid=None, verbose=False):
        
        self.pc_range   = pc_range
        self.patch_size = patch_size_px
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.patience   = patience
        self.mindelta   = mindelta
        self.lrate      = lrate
        self.savemodel  = savemodel
        self.regime     = regime
        self.npcs       = mlar_cp_train.shape[1]
        self.mlar_shape = (self.npcs, self.patch_size, self.patch_size, 1)
        self.snr_shape  = (self.npcs,)
        self.add_snr    = add_snr
        self.verbose    = verbose

        self.mlar_cp_train = mlar_cp_train
        self.mlar_cm_train = mlar_cm_train
        self.snr_cp_train  = snr_cp_train
        self.snr_cm_train  = snr_cm_train
        self.mlar_cp_valid = mlar_cp_valid
        self.mlar_cm_valid = mlar_cm_valid
        self.snr_cp_valid  = snr_cp_valid
        self.snr_cm_valid  = snr_cm_valid

        # Two MaxPooling3D layers of size 2 need at least 4 PCs and 4 pixels per patch
        if self.npcs < 4 or self.patch_size < 4:
            raise ValueError('The network needs sequences of at least 4 PCs and patches of at '
                             'least 4 pixels (got {} PCs and {} pixels).'.format(self.npcs, 
                                                                                  self.patch_size))


    def prepare_data(self):

        # Concatenate classes for the training set
        mlar_train  = np.concatenate((self.mlar_cp_train, self.mlar_cm_train))
        snr_train   = np.concatenate((self.snr_cp_train , self.snr_cm_train))
        label_train = np.concatenate((np.ones(len(self.mlar_cp_train)), 
                                      np.zeros(len(self.mlar_cm_train))))

        # Concatenate classes for the validation set
        mlar_valid  = np.concatenate((self.mlar_cp_valid, self.mlar_cm_valid))
        snr_valid   = np.concatenate((self.snr_cp_valid , self.snr_cm_valid))
        label_valid = np.concatenate((np.ones(len(self.mlar_cp_valid)), 
                                      np.zeros(len(self.mlar_cm_valid))))

        # Shuffle
        mlar_train, snr_train, self.y_train = shuffle(mlar_train, snr_train, label_train)
        mlar_valid, snr_valid, self.y_valid = shuffle(mlar_valid, snr_valid, label_valid)

        if self.verbose:
            print('Shapes for training:')
            print('mlar_train: ', mlar_train.shape)
            print('snr_train: ', snr_train.shape)
            print('y_train: ', self.y_train.shape)
            print('mlar_valid: ', mlar_valid.shape)
            print('snr_valid: ', snr_valid.shape)
            print('y_valid: ', self.y_valid.shape)
        
        # Reshape data for training (one channel)
        mlar_train_res = mlar_train.reshape(mlar_train.shape + (1,))
        mlar_valid_res = mlar_valid.reshape(mlar_valid.shape + (1,))
        snr_train_res  = snr_train.reshape(snr_train.shape[0], snr_train.shape[1])
        snr_valid_res  = snr_valid.reshape(snr_valid.shape[0], snr_valid.shape[1])

        # Final training & validation sets
        if self.add_snr:
            self.x_train = [mlar_train_res, snr_train_res]
            self.x_valid = [mlar_valid_res, snr_valid_res]
        else:
            self.x_train = mlar_train_res
            self.x_valid = mlar_valid_res


    def architecture(self):

        input_mlar = keras.Input(shape=self.mlar_shape, name='mlar_input')
        input_snr  = keras.Input(shape=self.snr_shape, name='snr_input')

        if self.add_snr:
            self.input =[input_mlar, input_snr]
        else:
            self.input =input_mlar

        # 1st CONV-LSTM block 
        x = keras.layers.ConvLSTM2D(filters=40, kernel_size=(3,3), strides=(1,1),
                                padding='same', return_sequences=True, dilation_rate=(1,1), 
                                activation='tanh')(input_mlar)
        x = keras.layers.SpatialDropout3D(0.75)(x)
        x = keras.layers.MaxPooling3D(pool_size=(2,2,2), strides=(2,2,2),
                                padding='valid', name='pooling_layer1')(x)

        # 2nd CONV-LSTM block 
        x = keras.layers.ConvLSTM2D(filters=80, kernel_size=(2,2), strides=(1,1),
                                padding='same', return_sequences=True, dilation_rate=(1,1), 
                                activation='tanh')(x)
        x = keras.layers.SpatialDropout3D(0.5)(x)
        x = keras.layers.MaxPooling3D(pool_size=(2,2,2), strides=(2,2,2),
                                padding='valid', name='pooling_layer2')(x)
        
        # Flatten layer
        x = keras.layers.Flatten(name='Flatten')(x)

        # Merge feature maps with S/N curves
        if self.add_snr:
            merge = keras.layers.concatenate([x,input_snr])
        else:
            merge = x

        # Last dense layers
        merged = keras.layers.Dense(128)(merge)
        merged = keras.layers.Activation('relu', name='activ_dense1')(merged)
        merged = keras.layers.Dropout(rate=0.5,  name='dropout_dense0')(merged)

        # Ouput layer
        self.output = keras.layers.Dense(1, activation='sigmoid')(merged)


    def run(self):

        start = time.time()
        ctime = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        self.regname = 'reg_'+str(self.regime[0])+'_'+str(self.regime[-1])

        if self.verbose:
            print(19*'--')
            msg = '\033[1mTrainer\033[0m running ({}-{} λ/D regime)'.format(self.regime[0], 
                                                                                    self.regime[-1])
            print(msg)
            print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
            print(19*'--')
   
        self.prepare_data()

        tf.get_logger().setLevel('ERROR')
        keras.backend.clear_session()
        self.architecture()

        self.model = keras.Model(inputs=self.input, outputs=self.output, name='NASODINN')

        lr_schedule = keras.optimizers.schedules.ExponentialDecay(
                         initial_learning_rate=self.lrate, decay_steps=self.lr_decay_steps,
                         decay_rate=self.lr_decay_rate)
        
        self.model.compile(loss='binary_crossentropy', metrics=['accuracy'], 
                          optimizer=Adam(lr_schedule))

        # Early stopping on the validation accuracy. The weights of the best epoch are the 
        # ones kept in the model.
        early_stopping = EarlyStopping(monitor='val_accuracy', mode='max', 
                            patience=self.patience, min_delta=self.mindelta,
                            restore_best_weights=True, verbose=self.verbose)

        if self.verbose:
            print('\nStarting training...')
            print('Training samples   = ', len(self.y_train))
            print('Validation samples = ', len(self.y_valid))

        self.hist = self.model.fit(self.x_train, self.y_train, batch_size=self.batch_size, 
                        epochs=self.max_epochs,initial_epoch=0, verbose=self.verbose, 
                        validation_data=(self.x_valid, self.y_valid),
                        callbacks=[early_stopping], shuffle=True)

        if self.savemodel:
            self.model.save(self.savemodel+'/nasodinn_model_'+str(self.regname)+'.keras')
        
        end = time.time()
        proc_time = np.round(int(end-start)/60, 2)
        if self.verbose:
            print('Execution time: '+str(proc_time)+' min.\n')
