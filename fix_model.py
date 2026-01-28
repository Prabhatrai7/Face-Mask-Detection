# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 03:16:36 2026

@author: Prabhat Rai
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Activation

def build_model():
    model = Sequential()

    model.add(Conv2D(64, (3,3), input_shape=(70,70,1)))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(2,2))

    model.add(Conv2D(128, (3,3)))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(2,2))

    model.add(Conv2D(256, (3,3)))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(2,2))

    model.add(Flatten())
    model.add(Dense(128, activation="relu"))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(16, activation="relu"))
    model.add(Dense(1, activation="sigmoid"))

    return model
