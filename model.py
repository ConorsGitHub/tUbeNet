# -*- coding: utf-8 -*-
"""
Created on Wed Jun  8 13:21:04 2022

@author: Natal
"""

"""To do:
Reduce layers to 4 to imrpove skeletal integrity, done
deep supervision
dice loss not entirely sufficient
Choose better loss for thin structures

longer range context
no attention to emphasize small structures (skeletons)
"""
#Import libraries
import os
from functools import partial
import tUbeNet_functions as tube

# import required objects and fuctions from keras
from tensorflow.python.keras.models import Model
# CNN layers
from tensorflow.python.keras.layers import (
    Input, concatenate, Conv3D, MaxPooling3D, 
    Conv3DTranspose, LeakyReLU, Dropout, Dense, Flatten, GroupNormalization, 
    UpSampling3D, Add, Multiply, Activation)
# opimiser
from tensorflow.python.keras.optimizers import Adam

# import tensor flow
import tensorflow as tf

# set backend and dim ordering
K=tf.keras.backend
K.set_image_data_format('channels_last')

# set memory limit on gpu
physical_devices = tf.config.list_physical_devices('GPU')
try:
    for gpu in physical_devices:
        tf.config.set_memory_growth(gpu, True)
except:
    pass


"""Model blocks"""
class AttnBlock(tf.keras.layers.Layer):
	def __init__(self, channels=32):
		super(AttnBlock,self).__init__()
		self.Wq = Conv3D(channels, (3, 3, 3), padding='same', kernel_initializer='he_uniform')
		self.Wk = Conv3D(channels, (3, 3, 3), padding='same', kernel_initializer='he_uniform')
		self.map = Conv3D(channels, (1, 1, 1), activation= 'sigmoid', padding='same', kernel_initializer='he_uniform')
	def call (self, query, key):
		w_query=self.Wq(query)
		w_key=self.Wk(key)
		dot_prod=tf.matmul(w_query, w_key, transpose_b=True)
		attn_map=self.map(dot_prod)
		return attn_map*query
    
def AttentionGate_3D(x, g, inter_channels):
    """
    x : skip connection from encoder
    g : gating signal from decoder
    inter_channels : usually x_channels // 2

    Returns: x * attention_coefficients
    """

    # 1×1×1 conv to reduce channels
    theta_x = Conv3D(inter_channels, kernel_size=1, strides=1, padding='same')(x)
    phi_g   = Conv3D(inter_channels, kernel_size=1, strides=1, padding='same')(g)

    # Make g and x spatially compatible
    upsample_g = UpSampling3D(size=(theta_x.shape[1] // phi_g.shape[1],
                                    theta_x.shape[2] // phi_g.shape[2],
                                    theta_x.shape[3] // phi_g.shape[3]))(phi_g)

    # Combine them
    add_xg = Add()([theta_x, upsample_g])
    act_xg = Activation('relu')(add_xg)

    # Produce attention coefficients (0–1 mask)
    psi = Conv3D(1, kernel_size=1, strides=1, padding='same')(act_xg)
    psi = Activation('sigmoid')(psi)

    # Attention mask * skip connection
    out = Multiply()([x, psi])

    return out

class EncodeBlock(tf.keras.layers.Layer):
	def __init__(self, channels=32, alpha=0.2, dropout=0.3):
		super(EncodeBlock,self).__init__()
		self.conv1 = Conv3D(channels, (3, 3, 3), activation= 'linear', padding='same', kernel_initializer='he_uniform')
		self.conv2 = Conv3D(channels, (3, 3, 3), activation= 'linear', padding='same', kernel_initializer='he_uniform')
		self.norm = GroupNormalization(groups=int(channels/4), axis=4)
		self.lrelu = LeakyReLU(negative_slope=alpha)
		self.pool = MaxPooling3D(pool_size=(2, 2, 2))
		self.dropout = Dropout(dropout)
	def call (self, x):
		conv1 = self.conv1(x)
		activ1 = self.lrelu(conv1)
		norm1 = self.norm(activ1)
		conv2 = self.conv2(norm1)
		activ2 = self.lrelu(conv2)
		norm2 = self.norm(activ2)
		pool = self.pool(norm2)
		drop = self.dropout(pool)
		return drop

class DecodeBlock(tf.keras.layers.Layer):
    def __init__(self, channels, alpha=1.0, attention=False):
        super().__init__()
        self.channels = channels
        self.alpha = alpha
        self.attention = attention

    def call(self, skip, x, attention=False):
        # upsample decoder feature map
        x = UpSampling3D(size=(2,2,2))(x)
        x = Conv3D(self.channels, 3, padding='same', activation='relu')(x)

        # apply attention gate
        if self.attention:
            inter_channels = skip.shape[-1] // 2 
            skip = AttentionGate_3D(skip, x, inter_channels)

        # concatenate skip + decoder features
        x = concatenate()([skip, x])

        # final convolution refining
        x = Conv3D(self.channels, 3, padding='same', activation='relu')(x)
        x = Conv3D(self.channels, 3, padding='same', activation='relu')(x)

        return x
    
class UBlock(tf.keras.layers.Layer):
	def __init__(self, channels=32, alpha=0.2):
		super(UBlock,self).__init__()     
		self.conv1 = Conv3D(channels, (3, 3, 3), activation= 'linear', padding='same', kernel_initializer='he_uniform')
		self.conv2 = Conv3D(int(channels/2), (3, 3, 3), activation= 'linear', padding='same', kernel_initializer='he_uniform')
		self.norm = GroupNormalization(groups=int(channels/4), axis=4)
		self.lrelu = LeakyReLU(negative_slope=alpha)
	def call (self, x):
		conv1 = self.conv1(x)
		activ1 = self.lrelu(conv1)
		norm1 = self.norm(activ1)
		conv2 = self.conv2(norm1)
		activ2 = self.lrelu(conv2)
		return activ2
    
class EncoderOnlyOutput(tf.keras.layers.Layer):
	def __init__(self, channels=64, alpha=0.2):
		super(EncoderOnlyOutput,self).__init__()
		self.flatten = Flatten()
		self.dense1 = Dense(channels, activation='linear', kernel_initializer='he_uniform')
		self.dense2 = Dense(2, activation='softmax') #classifier
		self.lrelu = LeakyReLU(negative_slope=alpha)
	def call (self, x):
		flatten = self.flatten(x)
		dense1 = self.dense1(flatten)
		activ1 = self.lrelu(dense1)
		dense2 = self.dense2(activ1)
		return dense2

"""Build Model"""
class tUbeNet(tf.keras.Model):   
    def __init__(self, n_classes=2, input_dims=(64,64,64), dropout=0.3, alpha=0.2, attention=False):
        super(tUbeNet,self).__init__()
        self.n_classes=n_classes
        self.input_dims=input_dims
        self.dropout=dropout
        self.alpha=alpha
        self.attention=attention
        
    def build_model(self, encoder_only=False):        
        inputs = Input((*self.input_dims, 1))
        
        # Encoder
        block1 = EncodeBlock(channels=32,  alpha=self.alpha, dropout=self.dropout)(inputs)
        block2 = EncodeBlock(channels=64,  alpha=self.alpha, dropout=self.dropout)(block1)
        block3 = EncodeBlock(channels=128, alpha=self.alpha, dropout=self.dropout)(block2)
        block4 = EncodeBlock(channels=256, alpha=self.alpha, dropout=self.dropout)(block3)

        # Bottleneck
        bottleneck = UBlock(channels=512, alpha=self.alpha)(block4)

        if encoder_only:
            output = EncoderOnlyOutput(channels=64, alpha=self.alpha)(bottleneck)

        else:
            # Decoder with attention
            upblock1 = DecodeBlock(channels=256, alpha=self.alpha, attention=self.attention)(block4, bottleneck)
            upblock2 = DecodeBlock(channels=128, alpha=self.alpha, attention=self.attention)(block3, upblock1)
            upblock3 = DecodeBlock(channels=64,  alpha=self.alpha, attention=self.attention)(block2, upblock2)
            upblock4 = DecodeBlock(channels=32,  alpha=self.alpha, attention=self.attention)(block1, upblock3)

            # Final output
            output = Conv3D(self.n_classes, (1, 1, 1), activation='softmax')(upblock4)

        model = Model(inputs=inputs, outputs=output)
        return model

    
    def selectLoss(self, loss_name, class_weights=None):
        """select loss from custom losses"""
        if loss_name == 'WCCE':
            custom_loss=partial(tube.weighted_crossentropy, weights=class_weights)
            custom_loss.__name__ = "custom_loss" #partial doesn't cope name or module attribute from function
            custom_loss.__module__ = tube.weighted_crossentropy.__module__
        elif loss_name == 'DICE BCE':
            custom_loss=partial(tube.DiceBCELoss,smooth=1e-6)
            custom_loss.__name__ = "custom_loss" #partial doesn't cope name or module attribute from function
            custom_loss.__module__ = tube.DiceBCELoss.__module__
        elif loss_name == 'focal':
            custom_loss=tf.keras.losses.CategoricalFocalCrossentropy(alpha=0.2, gamma=5)
        else:
            print('Loss not recognised, using categorical crossentropy')
            custom_loss='categorical_crossentropy'   
        return custom_loss

    def create(self, loss=None, class_weights=(1,1), learning_rate=1e-3, metrics=['accuracy'], encoder_only=False):
        custom_loss = self.selectLoss(loss,class_weights)
        
        #Check for multiple GPUs
        physical_devices = tf.config.list_physical_devices('GPU')
        n_gpus=len(physical_devices)
        if n_gpus >1:
            strategy = tf.distribute.MirroredStrategy()
            print("Creating model on {} GPUs".format(n_gpus))
            with strategy.scope():	
                model = self.build_model(encoder_only=encoder_only)
                model.compile(optimizer=Adam(learning_rate=learning_rate), loss=custom_loss, metrics=metrics)
        else:
            model = self.build_model(encoder_only=encoder_only)
            model.compile(optimizer=Adam(learning_rate=learning_rate), loss=custom_loss, metrics=metrics)
            
        print('Model Summary')
        model.summary()        
        return model
    
    def load_weights(self, filename=None, loss=None, class_weights=(1,1), 
            learning_rate=1e-5, metrics=['accuracy'], freeze_layers=0, fine_tune=False):
        """ Fine Tuning
        Replaces classifer layer and freezes shallow layers for fine tuning
        Inputs:
        filename = path to file containing model weights
        freeze_layers = number of layers to freeze for training (int, default 0)
        learning_rate = learning rate (float, default 1e-5)
        loss = loss function, function or string
        metrics = training metrics, list of functions or strings
        Outputs:
        model = compiled model
        """
        
        physical_devices = tf.config.list_physical_devices('GPU')
        n_gpus=len(physical_devices)
        
        # create path for file containing weights
        if filename is None:
            raise ValueError("model weights filename must be provided")
        if os.path.isfile(filename+'.h5'):
            mfile = filename+'.h5'
        elif os.path.isfile(filename+'.hdf5'):
            mfile = (filename+'.hdf5')
        else: mfile=filename
        
        custom_loss=self.selectLoss(loss,class_weights)
        
        if fine_tune:
            if n_gpus>1:
                strategy = tf.distribute.MirroredStrategy()
                print("Creating model on {} GPUs".format(n_gpus))
                with strategy.scope():
                    model = self.build_model()
                    # load weights into new model
                    model.load_weights(mfile)
                    
                    # recover the output from the last layer in the model and use as input to new Classifer
                    last = model.layers[-2].output
                    classifier = Conv3D(self.n_classes, (1, 1, 1), activation='softmax', name='newClassifier')(last)
                    model = Model(inputs=[model.input], outputs=[classifier])
                    # freeze weights for selected layers
                    for layer in model.layers[:freeze_layers]: layer.trainable = False
                    
                    model.compile(optimizer=Adam(learning_rate=learning_rate), loss=custom_loss, metrics=metrics)
            else:
                model = self.build_model()
                # load weights into new model
                model.load_weights(mfile)
                        
                # recover the output from the last layer in the model and use as input to new Classifer
                last = model.layers[-2].output
                classifier = Conv3D(self.n_classes, (1, 1, 1), activation='softmax', name='newClassifier')(last)
                model = Model(inputs=[model.input], outputs=[classifier])
                # freeze weights for selected layers
                for layer in model.layers[:freeze_layers]: layer.trainable = False
                        
                model.compile(optimizer=Adam(learning_rate=learning_rate), loss=custom_loss, metrics=metrics)

        else:
            if n_gpus>1:
                strategy = tf.distribute.MirroredStrategy()
                print("Creating model on {} GPUs".format(n_gpus))
                with strategy.scope():
                        model = self.build_model()
                        # load weights into new model
                        model.load_weights(mfile)
                        model.compile(optimizer=Adam(learning_rate=learning_rate), loss=custom_loss, metrics=metrics)
            else:
                model = self.build_model()
                # load weights into new model
                model.load_weights(mfile)
                model.compile(optimizer=Adam(learning_rate=learning_rate), loss=custom_loss, metrics=metrics)

        print('Model Summary')
        model.summary()
        return model
        
    def load_encoder(self, filename=None, loss=None, class_weights=(1,1), 
            learning_rate=1e-5, metrics=['accuracy']):
        """ Fine Tuning
        Replaces classifer layer and freezes shallow layers for fine tuning
        Inputs:
        filename = path to file containing model weights
        freeze_layers = number of layers to freeze for training (int, default 0)
        learning_rate = learning rate (float, default 1e-5)
        loss = loss function, function or string
        metrics = training metrics, list of functions or strings
        Outputs:
        model = compiled model
        """
        
        physical_devices = tf.config.list_physical_devices('GPU')
        n_gpus=len(physical_devices)
        # create path for file containing weights
        if filename is None:
            raise ValueError("model weights filename must be provided")
        if os.path.isfile(filename+'.h5'):
            mfile = filename+'.h5'
        elif os.path.isfile(filename+'.hdf5'):
            mfile = (filename+'.hdf5')
        else: print("No model weights file found")
        
        custom_loss=self.selectLoss(loss,class_weights)
        
        if n_gpus>1:
            strategy = tf.distribute.MirroredStrategy()
            print("Creating model on {} GPUs".format(n_gpus))
            with strategy.scope():
                # build and load weights into encoder only model
                encoder_model = self.build_model(encoder_only=True)
                encoder_model.load_weights(mfile)
                
                # build full model
                model = self.build_model()
                
                # transfer weights for all encoder layers, except dense layer
                for i, layer in enumerate(encoder_model.layers[:-1]):
                    print('Copying weights from', layer.name, 'to', model.layers[i].name)
                    weights = layer.get_weights()
                    model.layers[i].set_weights(weights)

                #Compile model
                model.compile(optimizer=Adam(learning_rate=learning_rate), loss=custom_loss, metrics=metrics)

        else:
            # build and load weights into encoder only model
            encoder_model = self.build_model(encoder_only=True)
            encoder_model.load_weights(mfile)
                
            # build full model
            model = self.build_model()
                
            # transfer weights for all encoder layers, except dense layer
            for i, layer in enumerate(encoder_model.layers[:-1]):
                print('Copying weights from', layer.name, 'to', model.layers[i].name)
                weights = layer.get_weights()
                model.layers[i].set_weights(weights)

            #Compile model
            model.compile(optimizer=Adam(learning_rate=learning_rate), loss=custom_loss, metrics=metrics)


        print('Model Summary')
        model.summary()
        return model
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        