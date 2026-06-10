#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import logging
import random
from time import time
from typing import Dict

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
# IMPORT REQUIRED LIBRARIES
# ----------------------------------------------------------------------------------------------------------------------
# basic python libraries
import pandas as pd
import tensorflow_hub as hub
import tensorflow_text as text
from feature_engine.encoding import OneHotEncoder, OrdinalEncoder
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, StandardScaler
from tqdm import tqdm

# ----------------------------------------------------------------------------------------------------------------------
# INITIALIZE LOGGER
# ----------------------------------------------------------------------------------------------------------------------

logger = logging.getLogger(__name__)
logging.getLogger().setLevel(logging.DEBUG)
FORMAT = "%(asctime)-15s %(message)s"
logging.basicConfig(
    format=FORMAT, level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S"
)
mpl_logger = logging.getLogger("matplotlib")
mpl_logger.setLevel(logging.WARNING)


def coding_BIN_online(df, binary_feats, bincat_dict, binary_type):
    if len(binary_feats) > 0:
        for key, value in bincat_dict.items():
            df[key] = df[key] == value

        if binary_type == "OneZero":
            df[binary_feats] = df[binary_feats].astype(int)
        elif binary_type == "PlusMinusOne":
            df[binary_feats] = df[binary_feats].astype(int) * 2 - 1

        BIN_data = df[binary_feats].to_numpy(dtype=np.float64)
    else:
        return np.zeros((df.shape[0], 0)), []

    return BIN_data


def coding_NUM_online(df, scaler_model, numeric_feats):
    if len(numeric_feats) > 0:
        NUM_data = scaler_model.transform(
            df[numeric_feats].fillna(0).to_numpy(dtype=np.float64)
        )
    else:
        NUM_data = np.zeros((df.shape[0], 0))
    return NUM_data


def coding_OHE_online(df, ohe_model, purely_categorical_feats):
    if len(purely_categorical_feats) > 0:
        OHE_data = ohe_model.transform(df[purely_categorical_feats])
        OHE_feats = OHE_data.columns
        OHE_data = OHE_data.to_numpy(dtype=np.float64)
    else:
        OHE_data = np.zeros((df.shape[0], 0))
        OHE_feats = []
    return OHE_data


"""
# Función de soporte para otro tipo de modelos NLP no usados ahora mismo
def encode_sentence(model, sentence):
    if sentence:
        word_vectors = [model.wv[word] for word in sentence if word in model.wv]
        if word_vectors:
            return np.mean(word_vectors, axis=0)
        else:
            return np.zeros(model.vector_size)
    else:
        word_vectors = np.zeros(model.vector_size)
        return word_vectors
"""


def coding_NLP_online(df_NLP, embed_model):

    NLP_data = np.array([], dtype=np.float64).reshape(df_NLP.shape[0], 0)

    batch_size = 32

    auxList = df_NLP.fillna("").tolist()

    break_flag = False
    for ii in tqdm(range(0, len(auxList), batch_size)):
        print("   EMBED {}".format(ii))
        if (ii + batch_size) > len(auxList):
            batch_size = len(auxList) - ii
            break_flag = True

        batch = auxList[ii : ii + batch_size]
        if ii == 0:
            vectors_NLP = embed_model(batch)
        else:
            vectors_NLP = np.append(vectors_NLP, embed_model(batch), axis=0)
        if break_flag:
            break

    NLP_data = np.hstack([NLP_data, vectors_NLP])

    return NLP_data


# ------------------------------------------------------------------------------
#
# ------------------------------------------------------------------------------
def coding_columns_online(
    df_train,
    binary_feats,
    bincat_dict,
    binary_type,
    scaler_model,
    numeric_feats,
    ohe_model,
    purely_categorical_feats,
    swivel20_model,
    cnnmulti512_model,
    nlp_feats,
    text_enc,
):
    """
    Encoding of data with text embeddings common for all text columns

    Parameters
    ----------
    df_train : dataframe
        Dataframe with train data
    df_test : dataframe
        Dataframe with test data
    binary_feats : list of str
        List with binary features in df_train and df_test
    binary_type : str
        Type of binary encoding ('OneZero', 'PlusMinusOne')
    numeric_feats : list of str
        List with numeric features in df_train and df_test
    normalization : str
        Type of normalization used for numeric features ('Standard', 'MinMax', 'MinMaxOne', 'MaxAbs')
    purely_categorical_feats : list of ste
        List with purely categorical features in df_train and df_test
    multiple_categorical_feats : list of str
        List with multi-categorical features in df_train and df_test
    nlp_feats : list of str
        List with text features in df_train and df_test (encoded using NLP methods)
    text_enc : str
        Type of NLP embedding
    model_path : str
        Path to the model
     : TYPE
        DESCRIPTION.

    Returns
    -------
    coded_data: numpy array
        Array with coded data
    coding_labels: list of str
        List with the names of the coding labels for every feature (except the NLP features)
    """

    # Numeric features
    logger.info("  *  Encoding numeric features: {}".format(numeric_feats))
    NUM_train = coding_NUM_online(
        df_train, scaler_model, numeric_feats
    )

    # Binary features
    logger.info("  *  Encoding binary features: {}".format(binary_feats))
    BIN_train = coding_BIN_online(
        df_train, binary_feats, bincat_dict, binary_type
    )

    # One-Hot-Encoding (OHE) of all the data sets
    logger.info(
        "  *  Encoding categorical features: {}".format(
            purely_categorical_feats
        )
    )
    OHE_train = coding_OHE_online(
        df_train, ohe_model, purely_categorical_feats
    )

    # Encode NLP features
    logger.info("  *  Encoding text features (NLP): {}".format(nlp_feats))

    NLP_train = np.zeros((df_train.shape[0], 0))

    for idx, feat_list in enumerate(nlp_feats):
        logger.info(
            "     + Encoding jointly {} columns: {}".format(
                len(feat_list), feat_list
            )
        )
        # Use the last specified encoding for additional features
        text_enc_type = text_enc[idx] if idx < len(text_enc) else text_enc[-1]

        # joint_text_train = df_train[feat_list].astype(str).apply(' '.join)
        joint_text_train = (
            df_train[feat_list].fillna("").astype(str).agg(" ".join, axis=1)
        )
        if text_enc_type == "SWIVEL20":
            NLP_train_feat_cur = coding_NLP_online(
                joint_text_train, swivel20_model
            )
        elif text_enc_type == "CNNmulti512":
            NLP_train_feat_cur = coding_NLP_online(
                joint_text_train, cnnmulti512_model
            )
        else:  # TODO: Meter un error mejor aquí
            print("error")
        NLP_train = np.hstack([NLP_train, NLP_train_feat_cur])

    # Train and test patterns and labels
    coded_data = np.hstack([NUM_train, BIN_train, OHE_train, NLP_train])

    return coded_data


#::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
def func_encoding_online(
    df_alarms,
    binary_feats,
    numeric_feats,
    purely_categorical_feats,
    nlp_feats,
    scaler_model,
    ohe_model,
    swivel20_model,
    cnnmulti512_model,
    bincat_dict,
    binary_type,
    text_enc,
):
    #::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    logger.info("Starting encoding")

    coded_data = coding_columns_online(
        df_alarms,
        binary_feats,
        bincat_dict,
        binary_type,
        scaler_model,
        numeric_feats,
        ohe_model,
        purely_categorical_feats,
        swivel20_model,
        cnnmulti512_model,
        nlp_feats,
        text_enc,
    )

    logger.info("   + Shape of data set is {}".format(coded_data.shape))

    return coded_data
