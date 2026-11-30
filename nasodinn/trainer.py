#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['train']

from tensorflow.keras.callbacks import EarlyStopping,ModelCheckpoint
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
from tensorflow.python.keras import backend as bk
from tensorflow import keras
from sklearn.utils import shuffle
import h5py
import numpy as np
import time
import datetime
from .utils import (h5_create_file, h5_create_group, h5_create_dataset, 
                    h5_fill_dataset, pca_space)


class train:

    """
        Python object for the NA-SODINN exoplanet detection algorithm (Cantero et al. 2023).

        Description
        -----------
        This class is designed to train the NA-SODINN neural network with TensorFlow Keras using the 
        training dataset generated in the 'generate' class. It splits the dataset into training and 
        validation sets and reshapes it to be the input of the model architecture.

        Parameters
        ----------
        mlar_cp : numpy array
            C+ image sequences.
        mlar_cm : numpy array
            C- image sequences.
        snr_cp : numpy array
            C+ S/N curves. The order must be the same as 'mlar_cp'.
        snr_cm : numpy array
            C- S/N curves. The order must be the same as 'mlar_cm'.
        train_size : float
            Rate of generated samples assigned to the training set. The rest will be for the 
            validation set. Default is 0.7.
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
        save : string
            Path to save outputs.
    """

        

    def __init__(self,  pc_range, patch_size_px, train_size=0.7, max_epochs=15, batch_size=120, 
                 patience=5, mindelta=0.001, lrate=0.003, add_snr=True, h5file=False, 
                 savemodel=False, regime=False, mlar_cp=None, mlar_cm=None, snr_cp=None, 
                 snr_cm=None, verbose=False):
        
        self.pc_range   = pc_range
        self.patch_size = patch_size_px
        self.train_size = train_size
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.patience   = patience
        self.mindelta   = mindelta
        self.lrate      = lrate
        self.savemodel  = savemodel
        self.regime     = regime
        self.h5file     = h5file
        self.npcs       = mlar_cp.shape[1]
        self.mlar_shape = (self.npcs, self.patch_size, self.patch_size, 1)
        self.snr_shape  = (self.npcs,)
        self.add_snr    = add_snr
        self.verbose    = verbose
    

        if not self.h5file:
            self.mlar_cp    = mlar_cp
            self.mlar_cm    = mlar_cm
            self.snr_cp     = snr_cp
            self.snr_cm     = snr_cm
            


    

    def prepare_data_local(self):

        nsamples_total = len(self.mlar_cp)
        nsamples_train = int(self.train_size*nsamples_total)

        # Randomly split C+ class in training & validation
        ind_train     = np.random.choice(len(self.mlar_cp), nsamples_train, replace=False)
        ind_valid     = list(set(np.arange(0,nsamples_total,1)) - set(ind_train))
        mlar_train_cp = [self.mlar_cp[i] for i in ind_train]
        mlar_valid_cp = [self.mlar_cp[i] for i in ind_valid]
        snr_train_cp  = [self.snr_cp[i] for i in ind_train]
        snr_valid_cp  = [self.snr_cp[i] for i in ind_valid]

        # Randomly split C- class training & validation
        ind_train     = np.random.choice(len(self.mlar_cm), nsamples_train, replace=False)
        ind_valid     = list(set(np.arange(0,nsamples_total,1)) - set(ind_train))
        mlar_train_cm = [self.mlar_cm[i] for i in ind_train]
        mlar_valid_cm = [self.mlar_cm[i] for i in ind_valid]
        snr_train_cm  = [self.snr_cm[i] for i in ind_train]
        snr_valid_cm  = [self.snr_cm[i] for i in ind_valid]

        # Concatenate classes for the training set
        mlar_train  = np.concatenate((mlar_train_cp, mlar_train_cm))
        snr_train   = np.concatenate((snr_train_cp , snr_train_cm))
        label_train = np.concatenate((np.ones(len(mlar_train_cp)), np.zeros(len(mlar_train_cm))))

        # Concatenate classes for the validation set
        mlar_valid  = np.concatenate((mlar_valid_cp, mlar_valid_cm))
        snr_valid   = np.concatenate((snr_valid_cp , snr_valid_cm))
        label_valid = np.concatenate((np.ones(len(mlar_valid_cp)), np.zeros(len(mlar_valid_cm))))

        # Shuffle
        mlar_train, snr_train, self.y_train = shuffle(mlar_train, snr_train, label_train)
        mlar_valid, snr_valid, self.y_valid = shuffle(mlar_valid, snr_valid, label_valid)

        print('Shapes for training:')
        print('mlar_train: ', mlar_train.shape)
        print('snr_train: ', snr_train.shape)
        print('y_train: ', self.y_train.shape)
        print('mlar_valid: ', mlar_valid.shape)
        print('snr_valid: ', snr_valid.shape)
        print('y_valid: ', self.y_valid.shape)
        
        # Reshape data for training
        mlar_train_res = mlar_train.reshape(mlar_train.shape[0], mlar_train.shape[1], 
                                            mlar_train.shape[2], mlar_train.shape[3],1)
        mlar_valid_res = mlar_valid.reshape(mlar_valid.shape[0], mlar_valid.shape[1], 
                                            mlar_valid.shape[2], mlar_valid.shape[3],1)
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
                                input_shape=self.mlar_shape,  padding='same', 
                                return_sequences=True, dilation_rate=(1,1), 
                                activation='tanh')(input_mlar)
        x = keras.layers.SpatialDropout3D(0.75)(x)
        x = keras.layers.MaxPooling3D(pool_size=(2,2,2), strides=(2,2,2),
                                padding='valid', name='pooling_layer1')(x)

        # 2nd CONV-LSTM block 
        x = keras.layers.ConvLSTM2D(filters=80, kernel_size=(2,2), strides=(1,1),
                                input_shape=self.mlar_shape, padding='same', 
                                return_sequences=True, dilation_rate=(1,1), 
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

    
    def prepare_data_h5(self):

        h5_create_dataset(self.savemodel+'/data.h5', where=self.regname+'/', name='x_train_mlar', 
                               shape=(0, len(self.pclist), self.patch_size, self.patch_size,1), 
                               maxshape=(None, len(self.pclist), self.patch_size, 
                                         self.patch_size, 1))
        h5_create_dataset(self.savemodel+'/data.h5', where=self.regname+'/', name='x_train_snr', 
                               shape=(0, len(self.pclist)), 
                               maxshape=(None, len(self.pclist)))
        h5_create_dataset(self.savemodel+'/data.h5', where=self.regname+'/', name='y_train', 
                               shape=(0,), 
                               maxshape=(None,))
        h5_create_dataset(self.savemodel+'/data.h5', where=self.regname+'/', name='x_valid_mlar', 
                               shape=(0, len(self.pclist), self.patch_size, self.patch_size,1), 
                               maxshape=(None, len(self.pclist), self.patch_size, 
                                         self.patch_size, 1))
        h5_create_dataset(self.savemodel+'/data.h5', where=self.regname+'/', name='x_valid_snr', 
                               shape=(0, len(self.pclist)), 
                               maxshape=(None, len(self.pclist)))
        h5_create_dataset(self.savemodel+'/data.h5', where=self.regname+'/', name='y_valid', 
                               shape=(0,), 
                               maxshape=(None,))
        

        ones,zeros=0,0
        with h5py.File(self.savemodel+'/data.h5', "a") as f:
            nsamp = f[self.regname+'/mlar_train'].shape[0]
            ind_train = np.random.choice(nsamp,nsamp, replace=False)
            nsamp = f[self.regname+'/mlar_valid'].shape[0]
            ind_valid = np.random.choice(nsamp,nsamp, replace=False)

            for i in ind_train:
                mlar = f[self.regname+'/mlar_train'][i]
                mlar = mlar.reshape(mlar.shape[0], mlar.shape[1], 
                                    mlar.shape[2],1)
                snr = f[self.regname+'/snr_train'][i]
                #snr = snr.reshape(snr.shape[0],)
                label = f[self.regname+'/labels_train'][i]
                if label==1: ones+=1
                if label==0: zeros+=1

                h5_fill_dataset(self.savemodel+'/data.h5', self.regname+'/', 'x_train_mlar', mlar, 
                                mode='mlar', reshape=True)
                h5_fill_dataset(self.savemodel+'/data.h5', self.regname+'/', 'x_train_snr', snr, 
                                mode='snr')
                h5_fill_dataset(self.savemodel+'/data.h5', self.regname+'/', 'y_train', label, 
                                mode='label')
            msg = 'Training samples   = {} ({} C+, {} C-)'.format(len(ind_train), ones, zeros)
            print(msg)
        
            ones,zeros=0,0
            for i in ind_valid:
                mlar = f[self.regname+'/mlar_valid'][i]
                mlar = mlar.reshape(mlar.shape[0], mlar.shape[1], 
                                    mlar.shape[2],1)
                snr = f[self.regname+'/snr_valid'][i]
                #snr = snr.reshape(snr.shape[0],)
                label = f[self.regname+'/labels_valid'][i]
                if label==1: ones+=1
                if label==0: zeros+=1

                h5_fill_dataset(self.savemodel+'/data.h5', self.regname+'/', 'x_valid_mlar', mlar, 
                                mode='mlar', reshape=True)
                h5_fill_dataset(self.savemodel+'/data.h5', self.regname+'/', 'x_valid_snr', snr, 
                                mode='snr')
                h5_fill_dataset(self.savemodel+'/data.h5', self.regname+'/', 'y_valid', label, 
                                mode='label')
            msg = 'Validation samples = {} ({} C+, {} C-)'.format(len(ind_valid), ones, zeros)
            print(msg)


    def __configure_machine(self):
        self.ngpu = len(tf.config.list_physical_devices('GPU'))
        self.ncpu = len(tf.config.list_physical_devices('CPU'))

        tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
        tf.keras.backend.clear_session()
        graph = tf.compat.v1.get_default_graph()
        config = tf.compat.v1.ConfigProto()
        config.gpu_options.allow_growth = True
        config.gpu_options.visible_device_list ='0'
        session = tf.compat.v1.Session(graph=graph, config=config)
        bk.set_session(session)


    def run(self):

        def binary_focal_loss(gamma=2.0, alpha=0.25):
            def loss(y_true, y_pred):
                epsilon = bk.epsilon()
                y_pred = bk.clip(y_pred, epsilon, 1. - epsilon)
                pt = tf.where(bk.equal(y_true, 1), y_pred, 1 - y_pred)
                return -bk.mean(alpha * bk.pow(1. - pt, gamma) * bk.log(pt))
            return loss
        
        def dual_focal_loss(alpha=0.25, beta=0.25, gamma=2.0, delta=2.0, smoothing=0.05):
            """
            Dual Focal Loss with optional label smoothing.
            
            alpha: weight for positive class term
            beta:  weight for negative class term
            gamma: focusing parameter for positive class
            delta: focusing parameter for negative class
            smoothing: amount of label smoothing to apply (0.0 disables it)
            """
            def loss(y_true, y_pred):
                epsilon = bk.epsilon()
                y_pred = bk.clip(y_pred, epsilon, 1. - epsilon)

                # 🧪 Apply label smoothing here
                if smoothing > 0.0:
                    y_true = y_true * (1.0 - smoothing) + 0.5 * smoothing

                pos_term = -alpha * bk.pow(1.0 - y_pred, gamma) * y_true * bk.log(y_pred)
                neg_term = -beta  * bk.pow(y_pred, delta) * (1.0 - y_true) * bk.log(1.0 - y_pred)

                return bk.mean(pos_term + neg_term)

            return loss
             
        start = time.time()
        ctime = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        self.regname = 'reg_'+str(self.regime[0])+'_'+str(self.regime[-1])

        if self.verbose:
            print(19*'--')
            msg = '\033[1mTrainer\033[0m running ({}-{} \u03BB/D regime)'.format(self.regime[0], 
                                                                                    self.regime[-1])
            print(msg)
            print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
            print(19*'--')
   
        if self.h5file:
            self.prepare_data_h5()
        else:
            self.prepare_data_local()

        self.__configure_machine()
        self.architecture()

        self.model = keras.Model(inputs=self.input, outputs=self.output, name='NASODINN')
    

        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
                         initial_learning_rate=self.lrate,decay_steps=10000,
                         decay_rate=0.01)
        
        ####
        #from tensorflow.keras.losses import BinaryCrossentropy
        #loss_fn = BinaryCrossentropy(label_smoothing=0.01)
        #self.model.compile(loss=loss_fn, metrics=['accuracy'], optimizer=Adam(lr_schedule))
        ####

        #self.model.compile(
        #    loss=dual_focal_loss(alpha=0.25, beta=0.25, gamma=2.0, delta=4.0, smoothing=0.01),
        #    metrics=['accuracy'],optimizer=Adam(lr_schedule)
        #)

        #self.model.compile(loss=binary_focal_loss(gamma=2.0, alpha=1), 
        #                   metrics=['accuracy'], optimizer=Adam(lr_schedule))
        
        self.model.compile(loss='binary_crossentropy', metrics=['accuracy'], 
                          optimizer=Adam(lr_schedule))
        


        early_stopping = EarlyStopping(monitor='val_accuracy', mode='auto', 
                            patience=self.patience, min_delta=self.mindelta,
                            verbose=True)
        mc = ModelCheckpoint('prueba.h5', monitor='val_accuracy', mode='max', 
                            save_best_only=True)

    
            
        if self.h5file:
            with h5py.File(self.savemodel+'/data.h5', "a") as f:
                self.hist = self.model.fit(x={'mlar_input': np.array(f[self.regname+'/x_train_mlar']), 
                                            'snr_input': np.array(f[self.regname+'/x_train_snr'])}, 
                                        y=np.array(f[self.regname+'/y_train']), 
                                        batch_size=self.batch_size, 
                                        epochs=self.max_epochs,
                                        initial_epoch=0, 
                                        verbose=True, 
                                        validation_data=({'mlar_input': np.array(f[self.regname+'/x_valid_mlar']), 
                                                        'snr_input': np.array(f[self.regname+'/x_valid_snr'])}, 
                                                        np.array(f[self.regname+'/y_valid'])),
                                        callbacks=[early_stopping,mc], 
                                        shuffle=True)
        else:
            if self.verbose:
                print('\nStarting training...')
                if self.add_snr:
                    print('Training samples   = ', len(self.x_train[0]))
                    print('Validation samples = ', len(self.x_valid[0]))
                else:
                    print('Training samples   = ', len(self.x_train))
                    print('Validation samples = ', len(self.x_valid))
            self.hist = self.model.fit(self.x_train, self.y_train, batch_size=self.batch_size, 
                            epochs=self.max_epochs,initial_epoch=0, verbose=self.verbose, 
                            validation_data=(self.x_valid, self.y_valid),
                            callbacks=[early_stopping,mc], shuffle=True)
            
        if self.savemodel:
            self.model.save(self.savemodel+'/nasodinn_model_'+str(self.regname)+'.h5')
        
        end = time.time()
        proc_time = np.round(int(end-start)/60, 2)
        if self.verbose:
            print('Execution time: '+str(proc_time)+' min.\n')
