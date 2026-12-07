#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['train', 'nasodinn_net', 'load_torch_model']

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils import shuffle
import numpy as np
import time
import datetime


def select_device(device=None):
    """ Device for the training and the inference: CUDA, Apple silicon (MPS) or CPU. """
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


class ConvLSTM2D(nn.Module):

    """
        Convolutional LSTM layer equivalent to the Keras ConvLSTM2D layer with its default 
        settings (return_sequences=True): sigmoid recurrent activation, tanh activation, 
        'same' padding, unit forget bias, Glorot-uniform input kernel and orthogonal 
        recurrent kernel. The input has shape (batch, time, channels, height, width).
    """

    def __init__(self, in_channels, filters, kernel_size):
        super().__init__()
        self.filters = filters
        self.kernel  = kernel_size
        # Asymmetric padding as in TensorFlow 'same' for even kernel sizes
        before = (kernel_size - 1) // 2
        after  = kernel_size - 1 - before
        self.pad = (before, after, before, after)

        # The four gates (i, f, c, o) are computed with a single convolution
        self.conv_x = nn.Conv2d(in_channels, 4*filters, kernel_size, bias=True)
        self.conv_h = nn.Conv2d(filters, 4*filters, kernel_size, bias=False)

        nn.init.xavier_uniform_(self.conv_x.weight)
        nn.init.orthogonal_(self.conv_h.weight)
        nn.init.zeros_(self.conv_x.bias)
        with torch.no_grad():
            self.conv_x.bias[filters:2*filters].fill_(1.)   # unit forget bias

    def forward(self, x):
        n, t, _, h, w = x.shape
        hs = x.new_zeros((n, self.filters, h, w))
        cs = x.new_zeros((n, self.filters, h, w))
        out = []
        for k in range(t):
            gates = self.conv_x(F.pad(x[:, k], self.pad)) + self.conv_h(F.pad(hs, self.pad))
            i, f, c, o = torch.chunk(gates, 4, dim=1)
            cs = torch.sigmoid(f)*cs + torch.sigmoid(i)*torch.tanh(c)
            hs = torch.sigmoid(o)*torch.tanh(cs)
            out.append(hs)
        return torch.stack(out, dim=1)


def max_pool3d(x):
    """ 3D max-pooling of size 2 (valid) over (time, height, width) of a tensor 
        (batch, channels, time, height, width). Written with a 2D pooling and a maximum over 
        pairs of frames because the 3D pooling is not available on Apple silicon (MPS). """
    n, c, t, h, w = x.shape
    x = F.max_pool2d(x.reshape(n, c*t, h, w), 2)
    t2 = t//2
    x = x.reshape(n, c, t, h//2, w//2)[:, :, :2*t2]
    return x.reshape(n, c, t2, 2, h//2, w//2).amax(dim=3)


class nasodinn_net(nn.Module):

    """
        NA-SODINN network (PyTorch version). Same architecture as the Keras model: two 
        ConvLSTM blocks (spatial dropout + 3D max-pooling), a flatten layer merged with the 
        S/N curve, a dense layer of 128 units and a sigmoid output. The forward pass 
        returns logits; 'predict' returns probabilities as the Keras model.

        Parameters
        ----------
        npcs : integer
            Number of principal components (length of the sequences).
        patch_size : integer
            Size of the patches in pixels.
        add_snr : boolean
            If True, the S/N curve is merged with the feature maps before the dense layers.
    """

    def __init__(self, npcs, patch_size, add_snr=True):
        super().__init__()
        self.npcs       = npcs
        self.patch_size = patch_size
        self.add_snr    = add_snr

        # 1st CONV-LSTM block
        self.convlstm1 = ConvLSTM2D(1, 40, 3)
        self.dropout1  = nn.Dropout3d(0.75)

        # 2nd CONV-LSTM block
        self.convlstm2 = ConvLSTM2D(40, 80, 2)
        self.dropout2  = nn.Dropout3d(0.5)

        # Dense layers
        nfeat = 80 * (npcs//4) * (patch_size//4) * (patch_size//4)
        if add_snr:
            nfeat += npcs
        self.dense1  = nn.Linear(nfeat, 128)
        self.dropout = nn.Dropout(0.5)
        self.output  = nn.Linear(128, 1)
        for layer in (self.dense1, self.output):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, mlar, snr=None):
        # mlar: (batch, time, height, width, 1) as in Keras -> (batch, time, 1, height, width)
        x = mlar.permute(0, 1, 4, 2, 3)

        x = self.convlstm1(x)
        x = self.dropout1(x.permute(0, 2, 1, 3, 4))   # (batch, channels, time, h, w)
        x = max_pool3d(x)

        x = self.convlstm2(x.permute(0, 2, 1, 3, 4))
        x = self.dropout2(x.permute(0, 2, 1, 3, 4))
        x = max_pool3d(x)

        x = torch.flatten(x, 1)
        if self.add_snr:
            x = torch.cat([x, snr], dim=1)

        x = self.dropout(F.relu(self.dense1(x)))
        return self.output(x)

    def device(self):
        return next(self.parameters()).device

    def predict(self, inputs, batch_size=512, verbose=False):
        """ Same call as the Keras model: a list [mlar, snr] (or [mlar]) of numpy arrays 
            with mlar of shape (n, npcs, patch, patch, 1). Returns an array (n, 1) of 
            probabilities. """
        if not isinstance(inputs, (list, tuple)):
            inputs = [inputs]
        mlar = np.asarray(inputs[0], dtype=np.float32)
        if mlar.ndim == 4:
            mlar = mlar[..., None]
        snr = np.asarray(inputs[1], dtype=np.float32) if self.add_snr else None

        self.eval()
        dev = self.device()
        scores = []
        with torch.no_grad():
            for i in range(0, len(mlar), batch_size):
                xb = torch.from_numpy(mlar[i:i+batch_size]).to(dev)
                sb = torch.from_numpy(snr[i:i+batch_size]).to(dev) if self.add_snr else None
                scores.append(torch.sigmoid(self(xb, sb)).cpu().numpy())
        return np.concatenate(scores)

    def save(self, filename):
        torch.save({'npcs': self.npcs, 'patch_size': self.patch_size, 'add_snr': self.add_snr,
                    'state_dict': self.state_dict()}, filename)

    def summary(self):
        nparams = sum(p.numel() for p in self.parameters())
        print(self)
        print('Total params: {:,}'.format(nparams))


def load_torch_model(filename, device=None):
    """ Load a model saved with nasodinn_net.save (.pt file). """
    ckpt  = torch.load(filename, map_location='cpu')
    model = nasodinn_net(ckpt['npcs'], ckpt['patch_size'], ckpt['add_snr'])
    model.load_state_dict(ckpt['state_dict'])
    return model.to(select_device(device)).eval()


class train:

    """
        Python object for the NA-SODINN exoplanet detection algorithm (Cantero et al. 2023).

        Description
        -----------
        PyTorch version of the trainer. It is the counterpart of the TensorFlow one 
        (trainer_tf.py) with the same interface, the same architecture, the same optimizer 
        (Adam with an exponential decay of the learning rate) and the same early stopping on 
        the validation accuracy. The model kept at the end is the one of the epoch with the 
        best validation accuracy.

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
            Folder where the trained model is saved (.pt file). False to not save it.
        device : string
            'cuda', 'mps' or 'cpu'. Default is None (the best one available).
    """

    # Decay of the learning rate along the training
    lr_decay_steps = 10000
    lr_decay_rate  = 0.01


    def __init__(self, pc_range, patch_size_px, max_epochs=15, batch_size=120, 
                 patience=5, mindelta=0.001, lrate=0.003, add_snr=True, 
                 savemodel=False, regime=False, mlar_cp_train=None, mlar_cm_train=None, 
                 snr_cp_train=None, snr_cm_train=None, mlar_cp_valid=None, mlar_cm_valid=None, 
                 snr_cp_valid=None, snr_cm_valid=None, device=None, verbose=False):
        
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
        self.add_snr    = add_snr
        self.device     = select_device(device)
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
        mlar_train, snr_train, label_train = shuffle(mlar_train, snr_train, label_train)
        mlar_valid, snr_valid, label_valid = shuffle(mlar_valid, snr_valid, label_valid)

        if self.verbose:
            print('Shapes for training:')
            print('mlar_train: ', mlar_train.shape)
            print('snr_train: ', snr_train.shape)
            print('y_train: ', label_train.shape)
            print('mlar_valid: ', mlar_valid.shape)
            print('snr_valid: ', snr_valid.shape)
            print('y_valid: ', label_valid.shape)

        # Tensors (one channel for the image sequences, labels as a column)
        to_t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))
        self.x_train = to_t(mlar_train)[..., None]
        self.x_valid = to_t(mlar_valid)[..., None]
        self.s_train = to_t(snr_train)
        self.s_valid = to_t(snr_valid)
        self.y_train = to_t(label_train)[:, None]
        self.y_valid = to_t(label_valid)[:, None]


    def architecture(self):
        self.model = nasodinn_net(self.npcs, self.patch_size, self.add_snr).to(self.device)


    def run_epoch(self, x, s, y, optimizer=None, scheduler=None):
        """ One pass over a set. With an optimizer the weights are updated (training), 
            otherwise the set is only evaluated. Returns the mean loss and the accuracy. """
        training = optimizer is not None
        self.model.train(training)
        n = len(y)
        order = torch.randperm(n) if training else torch.arange(n)
        loss_sum, correct = 0., 0
        with torch.set_grad_enabled(training):
            for i in range(0, n, self.batch_size):
                idx = order[i:i+self.batch_size]
                xb  = x[idx].to(self.device)
                sb  = s[idx].to(self.device) if self.add_snr else None
                yb  = y[idx].to(self.device)
                logits = self.model(xb, sb)
                loss   = F.binary_cross_entropy_with_logits(logits, yb)
                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                loss_sum += loss.item()*len(idx)
                correct  += ((logits > 0).float() == yb).sum().item()
        return loss_sum/n, correct/n


    def run(self):

        start = time.time()
        ctime = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        self.regname = 'reg_'+str(self.regime[0])+'_'+str(self.regime[-1])

        if self.verbose:
            print(19*'--')
            msg = '\033[1mTrainer\033[0m (PyTorch) running ({}-{} λ/D regime)'.format(self.regime[0], 
                                                                                    self.regime[-1])
            print(msg)
            print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
            print('Device: '+str(self.device))
            print(19*'--')
   
        self.prepare_data()
        self.architecture()

        # Adam with the exponential decay of the learning rate at each step (as Keras)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lrate, eps=1e-7)
        decay     = lambda step: self.lr_decay_rate**(step/self.lr_decay_steps)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, decay)

        if self.verbose:
            print('\nStarting training...')
            print('Training samples   = ', len(self.y_train))
            print('Validation samples = ', len(self.y_valid))

        # Early stopping on the validation accuracy. The weights of the best epoch are the 
        # ones kept in the model.
        self.hist = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
        best_acc, best_weights, wait = -np.inf, None, 0
        for epoch in range(self.max_epochs):
            t0 = time.time()
            loss, acc         = self.run_epoch(self.x_train, self.s_train, self.y_train, 
                                               optimizer, scheduler)
            val_loss, val_acc = self.run_epoch(self.x_valid, self.s_valid, self.y_valid)
            for key, val in zip(self.hist, (loss, acc, val_loss, val_acc)):
                self.hist[key].append(val)

            if self.verbose:
                print('Epoch {}/{} - {}s - loss: {:.4f} - accuracy: {:.4f} - val_loss: {:.4f} '
                      '- val_accuracy: {:.4f}'.format(epoch+1, self.max_epochs, 
                                                      int(time.time()-t0), loss, acc, 
                                                      val_loss, val_acc))

            if val_acc - self.mindelta > best_acc:
                best_acc     = val_acc
                best_weights = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    if self.verbose:
                        print('Epoch {}: early stopping'.format(epoch+1))
                    break

        if best_weights is not None:
            if self.verbose:
                print('Restoring model weights from the end of the best epoch.')
            self.model.load_state_dict(best_weights)
        self.model.eval()

        if self.savemodel:
            self.model.save(self.savemodel+'/nasodinn_model_'+str(self.regname)+'.pt')
        
        end = time.time()
        proc_time = np.round(int(end-start)/60, 2)
        if self.verbose:
            print('Execution time: '+str(proc_time)+' min.\n')
