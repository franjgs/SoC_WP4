#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 30 17:21:12 2023

@author: mlazaro
"""


import json
import logging
import os
import pickle
import random
from time import time
from typing import Dict

import gensim
import joblib
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
# IMPORT REQUIRED LIBRARIES
# ----------------------------------------------------------------------------------------------------------------------
# basic python libraries
import pandas as pd
import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_text as text
import yaml
from feature_engine.encoding import OneHotEncoder
from nltk.tokenize import ToktokTokenizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, StandardScaler, RobustScaler
from tqdm import tqdm

NUMPY_DTYPE = np.float32

"""
# Establecer el valor de la semilla. Debe ser el mismo en Macario y Birdy.
SEED_VALUE = 42

# 1. Fijar las semillas globales
random.seed(SEED_VALUE)
np.random.seed(SEED_VALUE)
tf.random.set_seed(SEED_VALUE)

# 2. **PASO CRÍTICO:** Forzar las operaciones deterministas para TensorFlow/Metal
# Esto obliga a TensorFlow a usar rutas de código que garantizan el mismo resultado.
os.environ['TF_DETERMINISTIC_OPS'] = '1'

# 3. Forzar el determinismo en operaciones que a menudo son no deterministas
# (Aunque las variables CUDNN son para NVIDIA, a menudo son leídas por el framework de Metal)
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
os.environ['PYTHONHASHSEED'] = str(SEED_VALUE)
"""
"""
# 2. **PASO CRÍTICO:** Forzar las operaciones deterministas para TensorFlow/Metal
# Esto obliga a TensorFlow a usar rutas de código que garantizan el mismo resultado.
os.environ['TF_DETERMINISTIC_OPS'] = '1'
tf.config.experimental.enable_op_determinism()
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
"""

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



def coding_BIN2(
    df_train,
    df_test,
    binary_feats,
    bincat_dict,
    binary_type,
    subversion="prueba",
):
    if len(binary_feats) > 0:
        for key, value in bincat_dict.items():
            df_train[key] = df_train[key] == value
            df_test[key] = df_test[key] == value

        if binary_type == "OneZero":
            df_train[binary_feats] = df_train[binary_feats].astype(int)
            df_test[binary_feats] = df_test[binary_feats].astype(int)
        elif binary_type == "PlusMinusOne":
            df_train[binary_feats] = df_train[binary_feats].astype(int) * 2 - 1
            df_test[binary_feats] = df_test[binary_feats].astype(int) * 2 - 1

        BIN_labels = binary_feats
        BIN_train = df_train[binary_feats].to_numpy(dtype=np.float64)
        BIN_test = df_test[binary_feats].to_numpy(dtype=np.float64)

    else:
        BIN_train = np.zeros((df_train.shape[0], 0))
        BIN_test = np.zeros((df_test.shape[0], 0))
        BIN_labels = []

    with open("config/inference_config_" + subversion + ".yaml", "r") as file:
        yaml_dict = yaml.safe_load(file)

    yaml_dict["params"]["binary_feats"] = BIN_labels
    yaml_dict["params"]["bincat_dict"] = bincat_dict
    yaml_dict["params"]["binary_type"] = binary_type

    with open("config/inference_config_" + subversion + ".yaml", "w") as file:
        yaml.dump(yaml_dict, file, default_flow_style=False)

    return BIN_train, BIN_test, BIN_labels


def coding_NUM2(df_train, df_test, numeric_feats, normalization, subversion="prueba", impute_median=False):
    """
    Process numerical features with optional median imputation and scaling.

    Behavior rules
    --------------
    - If normalization is None or "None", numerical features are returned in
      their original numeric scale, without any scaler.
    - In that raw mode, values are not standardized or rescaled.
    - If a scaler is requested, the output is converted to NUMPY_DTYPE after
      transformation for memory efficiency and consistency.

    Parameters
    ----------
    df_train : pd.DataFrame
        Training dataframe.
    df_test : pd.DataFrame
        Test dataframe.
    numeric_feats : list
        Numerical feature names.
    normalization : str or None
        Scaling mode. If None or "None", no scaling is applied.
    subversion : str
        Experiment subversion used for config/model persistence.
    impute_median : bool
        Whether to fill missing values using the training median.

    Returns
    -------
    tuple
        (NUM_train, NUM_test, NUM_labels)
    """
    scaler = None
    NUM_labels = list(numeric_feats)
    imputation_values = {}

    if len(numeric_feats) > 0:
        # ------------------------------------------------------------------
        # 1. Optional median imputation
        # ------------------------------------------------------------------
        if impute_median:
            imputation_values = df_train[numeric_feats].median().to_dict()
            df_train_imputed = df_train[numeric_feats].fillna(imputation_values)
            df_test_imputed = df_test[numeric_feats].fillna(imputation_values)
        else:
            df_train_imputed = df_train[numeric_feats]
            df_test_imputed = df_test[numeric_feats]

        # ------------------------------------------------------------------
        # 2. No scaling: keep raw numeric values as they come
        # ------------------------------------------------------------------
        if normalization in [None, "None"]:
            NUM_train = df_train_imputed.to_numpy(copy=True)

            if df_test.shape[0] > 0:
                NUM_test = df_test_imputed.to_numpy(copy=True)
            else:
                NUM_test = np.zeros((0, len(numeric_feats)), dtype=NUM_train.dtype)

            scaler = None

        # ------------------------------------------------------------------
        # 3. Scaled numeric block
        # ------------------------------------------------------------------
        else:
            if normalization == "RobustScaler":
                scaler = RobustScaler()
            elif normalization == "MinMax":
                scaler = MinMaxScaler()
            elif normalization == "MinMaxOne":
                scaler = MinMaxScaler(feature_range=(-1, 1))
            elif normalization == "MaxAbs":
                scaler = MaxAbsScaler()
            else:
                scaler = StandardScaler()

            train_np = df_train_imputed.to_numpy(dtype=NUMPY_DTYPE, copy=True)
            NUM_train = scaler.fit_transform(train_np).astype(NUMPY_DTYPE, copy=False)

            if df_test.shape[0] > 0:
                test_np = df_test_imputed.to_numpy(dtype=NUMPY_DTYPE, copy=True)
                NUM_test = scaler.transform(test_np).astype(NUMPY_DTYPE, copy=False)
            else:
                NUM_test = np.zeros((0, len(numeric_feats)), dtype=NUMPY_DTYPE)

    else:
        NUM_train = np.zeros((df_train.shape[0], 0), dtype=NUMPY_DTYPE)
        NUM_test = np.zeros((df_test.shape[0], 0), dtype=NUMPY_DTYPE)
        NUM_labels = []

    # ----------------------------------------------------------------------
    # 4. Persistence
    # ----------------------------------------------------------------------
    with open(f"config/inference_config_{subversion}.yaml", "r") as file:
        yaml_dict = yaml.safe_load(file)

    if scaler is not None:
        save_path = os.path.join(
            yaml_dict["deps"]["model"]["model_path"],
            f"scaler_model_{subversion}.joblib"
        )
        joblib.dump(scaler, save_path)

    yaml_dict["params"]["numeric_feats"] = NUM_labels
    yaml_dict["params"]["numeric_imputation_values"] = imputation_values
    yaml_dict["params"]["numeric_imputation_enabled"] = impute_median

    with open(f"config/inference_config_{subversion}.yaml", "w") as file:
        yaml.dump(yaml_dict, file, default_flow_style=False)

    return NUM_train, NUM_test, NUM_labels

def coding_OHE2(
    df_train, df_test, purely_categorical_feats, subversion="prueba"
):

    if len(purely_categorical_feats) > 0:
        ohe = OneHotEncoder()
        OHE_train = ohe.fit_transform(df_train[purely_categorical_feats])
        # Save Joblib
        OHE_test = ohe.transform(df_test[purely_categorical_feats])
        OHE_test.fillna(0, inplace=True)

        OHE_labels = list(OHE_train.columns)
        OHE_train = OHE_train.to_numpy(dtype=np.float64)
        OHE_test = OHE_test.to_numpy(dtype=np.float64)
    else:
        # Inicializamos ohe como None para poder comprobar después si se creó
        ohe = None
        # Sin variables categóricas → matrices vacías
        OHE_train = np.zeros((df_train.shape[0], 0), dtype=np.float64)
        OHE_test = np.zeros((df_test.shape[0], 0), dtype=np.float64)
        OHE_labels = []

    # ------------------------------------------------------------------
    # Guardado seguro: solo si realmente se creó un encoder
    # ------------------------------------------------------------------
    with open("config/inference_config_" + subversion + ".yaml", "r") as file:
        yaml_dict = yaml.safe_load(file)

    # Solo guardamos el encoder si existe
    if ohe is not None:
        joblib.dump(
            ohe,
            os.path.join(
                yaml_dict["deps"]["model"]["model_path"],
                "ohe_model_" + subversion + ".joblib",
            ),
        )

    # Actualizamos el YAML
    yaml_dict["params"]["purely_categorical_feats"] = purely_categorical_feats
    yaml_dict["params"]["ohe_feats"] = OHE_labels

    with open("config/inference_config_" + subversion + ".yaml", "w") as file:
        yaml.dump(yaml_dict, file, default_flow_style=False)

    return OHE_train, OHE_test, OHE_labels

def coding_MHE(df_train, df_test, multiple_categorical_feats):

    if len(multiple_categorical_feats) > 0:
        cats2remove = ["", "missing"]
        MHE_train = np.array([], dtype=np.float64).reshape(
            df_train.shape[0], 0
        )
        MHE_test = np.array([], dtype=np.float64).reshape(df_test.shape[0], 0)
        MHE_labels = []

        for feat in multiple_categorical_feats:
            feat_values_train = (
                df_train[feat]
                .fillna("")
                .apply(str)
                .apply(lambda x: [s for s in x.lower().split(", ")])
            )
            feat_values_test = (
                df_test[feat]
                .fillna("")
                .apply(str)
                .apply(lambda x: [s for s in x.lower().split(", ")])
            )

            feat_categories = []
            for elem in feat_values_train.value_counts().index.to_list():
                feat_categories += elem

            feat_categories = list(set(feat_categories))
            feat_categories.sort()
            feat_categories = [
                x for x in feat_categories if x not in cats2remove
            ]

            feat_df_train = pd.DataFrame()
            feat_df_test = pd.DataFrame()
            for cat in feat_categories:
                # feat_df_train.insert(loc=feat_df_train.shape[1], column=feat+"_"+cat,
                #               value=feat_values_train.apply(lambda x: cat in x))
                # feat_df_test.insert(loc=feat_df_test.shape[1], column=feat+"_"+cat,
                #               value=feat_values_test.apply(lambda x: cat in x))

                # Modified to avoid Perfomance Warning (DataFrame is highly fragmented)
                feat_df_train = pd.concat(
                    [
                        feat_df_train,
                        pd.DataFrame(
                            {
                                feat
                                + "_"
                                + cat: feat_values_train.apply(
                                    lambda x: cat in x
                                )
                            }
                        ),
                    ],
                    axis=1,
                )
                feat_df_test = pd.concat(
                    [
                        feat_df_test,
                        pd.DataFrame(
                            {
                                feat
                                + "_"
                                + cat: feat_values_test.apply(
                                    lambda x: cat in x
                                )
                            }
                        ),
                    ],
                    axis=1,
                )

            MHE_labels += list(feat_df_train.columns)
            MHE_train = np.hstack(
                [MHE_train, feat_df_train.astype(int).to_numpy()]
            )
            MHE_test = np.hstack(
                [MHE_test, feat_df_test.astype(int).to_numpy()]
            )

    else:
        MHE_train = np.zeros((df_train.shape[0], 0))
        MHE_test = np.zeros((df_test.shape[0], 0))
        MHE_labels = []

    return MHE_train, MHE_test, MHE_labels

def encode_sentence(model, sentence):
    """
    Encodes a sentence (list of tokens) using a pre-trained word embedding model.

    Args:
        model: A pre-trained Gensim Word2Vec or FastText model.
        sentence (list): List of tokens representing the sentence.

    Returns:
        numpy.ndarray: The encoded sentence as a NumPy array. Returns a zero vector
            if the sentence is empty.
    """
    if sentence:
        word_vectors = [
            model.wv[word] for word in sentence if word in model.wv
        ]
        if word_vectors:
            return np.mean(word_vectors, axis=0)
        else:
            return np.zeros(model.vector_size)
    else:
        word_vectors = np.zeros(model.vector_size)
        return word_vectors



def coding_NLP2(df_train_NLP, df_test_NLP, text_enc, model_path, subversion):

    # Embeddings with Count Vectorizer
    if text_enc == "CountVectorizer":

        logger.info("   %s : Processing column (Train)" % (text_enc))
        auxList = df_train_NLP.fillna("empty").tolist()

        vectorizer = CountVectorizer(min_df=1)  # , max_features=50)
        vectors_SKL = vectorizer.fit_transform(auxList)  # Sparse matrix
        vectors_SKL_mat = vectors_SKL.todense()

        NLP_train = vectors_SKL_mat

        logger.info("   %s : Processing column (Test)" % (text_enc))
        if df_test_NLP.shape[0] > 0:
            auxList = df_test_NLP.fillna("empty").tolist()
            vectors_SKL = vectorizer.transform(auxList)  # Sparse matrix
            vectors_SKL_mat = vectors_SKL.todense()

            NLP_test = vectors_SKL_mat
        else:
            NLP_test = np.zeros((df_test_NLP.shape[0], 0))

    # Embeddings with FastText or Word2Vec(Gensim)
    elif text_enc[0:8] in ["FastText", "Word2Vec"]:
        # FastTest works faster if size is multiple of 4
        size_model = int(text_enc[8:])

        tokenizer = ToktokTokenizer()

        logger.info("   {} : Processing (Train)".format(text_enc))

        auxList = df_train_NLP.fillna("").tolist()
        auxToken = [tokenizer.tokenize(doc) for doc in auxList]

        if text_enc[0:8] == "FastText":
            model = gensim.models.FastText(
                min_count=1, vector_size=size_model, workers=1
            )
        else:
            model = gensim.models.Word2Vec(
                min_count=1, vector_size=size_model, workers=1
            )

        model.build_vocab(auxToken, progress_per=100000)

        t = time()
        model.train(
            auxToken,
            total_examples=model.corpus_count,
            epochs=30,
            report_delay=1,
        )
        logger.info(
            "Training time ({} model): {} minutes".format(
                text_enc, round((time() - t) / 60, 2)
            )
        )

        NLP_train = np.array(
            [encode_sentence(model, sentence) for sentence in auxToken]
        )

        logger.info("   %s : Processing column (Test)" % (text_enc))
        if df_test_NLP.shape[0] > 0:
            auxList = df_test_NLP.fillna("").tolist()
            auxToken = [tokenizer.tokenize(doc) for doc in auxList]
            NLP_test = np.array(
                [encode_sentence(model, sentence) for sentence in auxToken]
            )
        else:
            NLP_test = np.zeros((df_test_NLP.shape[0], 0))

    elif text_enc in [
        "GoogleNews20",
        "GoogleNews128",
        "SWIVEL20",
        "NNLM128",
        "CNNmulti512",
    ]:
        NLP_train = np.array([], dtype=np.float64).reshape(
            df_train_NLP.shape[0], 0
        )
        NLP_test = np.array([], dtype=np.float64).reshape(
            df_test_NLP.shape[0], 0
        )

        batch_size = 4096

        if text_enc == "GoogleNews20":
            embed = hub.load(
                "https://tfhub.dev/google/tf2-preview/gnews-swivel-20dim/1"
            )
        elif text_enc == "GoogleNews128":
            embed = hub.KerasLayer("https://tfhub.dev/google/nnlm-en-dim128/2")
        elif text_enc == "NNLM128":
            # embed = hub.load("https://tfhub.dev/google/tf2-preview/nnlm-es-dim128-with-normalization/1")
            embed = hub.load(
                "https://tfhub.dev/google/nnlm-es-dim128-with-normalization/2"
            )
        elif text_enc == "CNNmulti512":

            embed = hub.load(
                "https://tfhub.dev/google/universal-sentence-encoder-multilingual/3"
            )
            tf.saved_model.save(
                embed, os.path.join(model_path, "cnn512_" + subversion)
            )

            embed = tf.saved_model.load(
                os.path.join(model_path, "cnn512_" + subversion)
            )
        elif text_enc == "SWIVEL20no":
            # Google Gnews-swivel (Malfunction: different words have the same embeddings)
            embed = hub.load(
                "https://www.kaggle.com/models/google/gnews-swivel/TensorFlow2/tf2-preview-20dim/1"
            )
        elif text_enc == "SWIVEL20":
            # Google Gnews-swivel with pre-built OOV

            embed = hub.load(
                "https://www.kaggle.com/models/google/gnews-swivel/TensorFlow2/tf2-preview-20dim-with-oov/1"
            )
            tf.saved_model.save(
                embed, os.path.join(model_path, "swivel20_" + subversion)
            )

            embed = tf.saved_model.load(
                os.path.join(model_path, "swivel20_" + subversion)
            )

        auxList = df_train_NLP.fillna("").tolist()

        break_flag = False
        for ii in tqdm(range(0, len(auxList), batch_size)):
            print("   EMBED {}".format(ii))
            if (ii + batch_size) > len(auxList):
                batch_size = len(auxList) - ii
                break_flag = True

            batch = auxList[ii : ii + batch_size]
            if ii == 0:
                vectors_NLP = embed(batch)
            else:
                vectors_NLP = np.append(vectors_NLP, embed(batch), axis=0)
            if break_flag:
                break

        NLP_train = np.hstack([NLP_train, vectors_NLP])

        logger.info("   %s : Processing column (Test)" % (text_enc))

        if df_test_NLP.shape[0] > 0:

            auxList = df_test_NLP.fillna("empty").tolist()

            break_flag = False
            for ii in tqdm(range(0, len(auxList), batch_size)):

                if (ii + batch_size) > len(auxList):
                    batch_size = len(auxList) - ii
                    break_flag = True

                batch = auxList[ii : ii + batch_size]
                if ii == 0:
                    vectors_NLP = embed(batch)
                else:
                    vectors_NLP = np.append(vectors_NLP, embed(batch), axis=0)
                if break_flag:
                    break

            NLP_test = np.hstack([NLP_test, vectors_NLP])

    elif text_enc in ["BERT128", "BERT768", "LaBSE"]:
        NLP_train = np.array([], dtype=np.float64).reshape(
            df_train_NLP.shape[0], 0
        )
        NLP_test = np.array([], dtype=np.float64).reshape(
            df_test_NLP.shape[0], 0
        )

        if text_enc == "BERT128":
            batch_size = 128
            preprocessor = hub.KerasLayer(
                "https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3"
            )
            encoder = hub.KerasLayer(
                "https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-4_H-128_A-2/2",
                trainable=True,
            )
        elif text_enc == "BERT768":
            batch_size = 128
            preprocessor = hub.KerasLayer(
                "https://kaggle.com/models/tensorflow/bert/TensorFlow2/en-cased-preprocess/3"
            )
            encoder = hub.KerasLayer(
                "https://www.kaggle.com/models/tensorflow/bert/TensorFlow2/en-cased-l-12-h-768-a-12/4",
                trainable=True,
            )

        elif text_enc == "LaBSE":
            batch_size = 256
            # preprocessor = hub.KerasLayer(
            #  "https://tfhub.dev/google/universal-sentence-encoder-cmlm/multilingual-preprocess/2") # hub.KerasLayer(os.path.join(model_path, "LaBSE_v2_preprocessor"))
            # encoder =  hub.KerasLayer("https://tfhub.dev/google/LaBSE/2") # hub.KerasLayer(os.path.join(model_path, "LaBSE_v2"))
            #
            preprocessor = hub.KerasLayer(
                "https://kaggle.com/models/google/universal-sentence-encoder/TensorFlow2/cmlm-multilingual-preprocess/2"
            )
            encoder = hub.KerasLayer(
                "https://www.kaggle.com/models/google/labse/TensorFlow2/labse/2"
            )
            #
            # preprocessor = hub.KerasLayer(os.path.join(model_path, "LaBSE_v2_preprocessor"))
            # encoder =  hub.KerasLayer(os.path.join(model_path, "LaBSE_v2"))

        logger.info("   %s : Processing column (Train)" % (text_enc))

        auxList = df_train_NLP.fillna("empty").tolist()

        break_flag = False
        for ii in tqdm(range(0, len(auxList), batch_size)):

            if (ii + batch_size) > len(auxList):
                batch_size = len(auxList) - ii
                break_flag = True

            batch = auxList[ii : ii + batch_size]
            if ii == 0:
                vectors_NLP = encoder(preprocessor(batch))["default"].numpy()
            else:
                vectors_NLP = np.append(
                    vectors_NLP,
                    encoder(preprocessor(batch))["default"].numpy(),
                    axis=0,
                )
            if break_flag:
                break

        NLP_train = np.hstack([NLP_train, vectors_NLP])

        logger.info("   %s : Processing column (Test)" % (text_enc))
        if df_test_NLP.shape[0] > 0:
            auxList = df_test_NLP.fillna("empty").tolist()

            break_flag = False
            for ii in tqdm(range(0, len(auxList), batch_size)):

                if (ii + batch_size) > len(auxList):
                    batch_size = len(auxList) - ii
                    break_flag = True

                batch = auxList[ii : ii + batch_size]
                if ii == 0:
                    vectors_NLP = encoder(preprocessor(batch))[
                        "default"
                    ].numpy()
                else:
                    vectors_NLP = np.append(
                        vectors_NLP,
                        encoder(preprocessor(batch))["default"].numpy(),
                        axis=0,
                    )
                if break_flag:
                    break

            NLP_test = np.hstack([NLP_test, vectors_NLP])

    else:
        raise TypeError("Text encodign not implemented")

    return NLP_train, NLP_test



# ------------------------------------------------------------------------------
#
# ------------------------------------------------------------------------------
def coding_columns2(
    df_train,
    df_test,
    binary_feats,
    bincat_dict,
    binary_type,
    numeric_feats,
    normalization,
    purely_categorical_feats,
    multiple_categorical_feats,
    nlp_feats,
    text_enc,
    model_path,
    subversion,
):
    """
    Encodes raw data into a numerical feature matrix using multiple encoding strategies.

    This function processes numerical, binary, categorical (OHE), multi-categorical (MHE),
    and text features (NLP). It supports three normalization modes via the 'normalization' parameter:
    1. Local: Only scales 'numeric_feats' (Standard, MinMax, etc.).
    2. Global: Scales the entire concatenated vector (prefix "Global_").
    3. None: Returns raw values.

    Args:
        df_train (pd.DataFrame): Training data.
        df_test (pd.DataFrame): Test/Validation data.
        binary_feats (list): List of binary feature names.
        bincat_dict (dict): Dictionary for binary category mapping.
        binary_type (str): Type of binary encoding ("OneZero", "PlusMinusOne").
        numeric_feats (list): List of continuous numerical feature names.
        normalization (str): Normalization type. If starts with "Global_", applies to all features.
        purely_categorical_feats (list): Features for One-Hot Encoding.
        multiple_categorical_feats (list): Features for Multi-Hot Encoding.
        nlp_feats (list): Nested list of text features to be encoded jointly.
        text_enc (list): List of encoding methods for each text group (e.g., 'fasttext', 'tfidf').
        model_path (str): Base path to save/load scalers and models.
        subversion (str): Unique identifier for the experiment version.

    Returns:
        tuple: (x_train, y_train, x_test, y_test, coding_labels)
            - x_train/x_test (np.ndarray): Final encoded feature matrices.
            - y_train/y_test (np.ndarray): Integer labels (0/1).
            - coding_labels (list): Names for all generated features.
    """

    # --- Normalization Control Logic ---
    # Decouple whether we scale only numeric block or the whole resulting vector
    is_global = False
    actual_norm = normalization
    
    if isinstance(normalization, str) and normalization.startswith("Global_"):
        is_global = True
        actual_norm = normalization.replace("Global_", "")
        logger.info(f"  [!] Global Normalization requested: {actual_norm}")
    
    # If global is active, we pass None to coding_NUM2 to avoid double scaling
    num_norm_param = None if (is_global or normalization in [None, "None"]) else actual_norm

    # 1. Encode Numeric Features
    logger.info(f"  * Encoding numeric features: {numeric_feats}")
    NUM_train, NUM_test, NUM_labels = coding_NUM2(
        df_train, df_test, numeric_feats, num_norm_param, subversion
    )

    # Update inference configuration YAML
    with open(f"config/inference_config_{subversion}.yaml", "r") as file:
        yaml_dict = yaml.safe_load(file)
    yaml_dict["params"]["nlp_feats"] = nlp_feats
    yaml_dict["params"]["text_enc"] = text_enc
    with open(f"config/inference_config_{subversion}.yaml", "w") as file:
        yaml.dump(yaml_dict, file, default_flow_style=False)

    # 2. Encode Binary and Categorical Features (OHE/MHE)
    logger.info(f"  * Encoding binary features: {binary_feats}")
    BIN_train, BIN_test, BIN_labels = coding_BIN2(
        df_train, df_test, binary_feats, bincat_dict, binary_type, subversion
    )

    logger.info(f"  * Encoding categorical features (OHE): {purely_categorical_feats}")
    OHE_train, OHE_test, OHE_labels = coding_OHE2(
        df_train, df_test, purely_categorical_feats, subversion
    )

    logger.info(f"  * Encoding multi-categorical features (MHE): {multiple_categorical_feats}")
    MHE_train, MHE_test, MHE_labels = coding_MHE(
        df_train, df_test, multiple_categorical_feats
    )

    # 3. Encode NLP Features (Text Embeddings)
    logger.info(f"  * Encoding text features (NLP): {nlp_feats}")
    NLP_train_total = np.zeros((df_train.shape[0], 0), dtype=NUMPY_DTYPE)
    NLP_test_total = np.zeros((df_test.shape[0], 0), dtype=NUMPY_DTYPE)
    NLP_labels = []

    for idx, feat_list in enumerate(nlp_feats):
        # Select specific encoder or fallback to the last one in the list
        text_enc_type = text_enc[idx] if idx < len(text_enc) else text_enc[-1]
        
        # Merge text columns in the group
        joint_text_train = df_train[feat_list].fillna("").astype(str).agg(" ".join, axis=1)
        joint_text_test = df_test[feat_list].fillna("").astype(str).agg(" ".join, axis=1)

        # Call individual NLP encoder
        cur_nlp_tr, cur_nlp_te = coding_NLP2(
            joint_text_train, joint_text_test, text_enc_type, model_path, subversion
        )
        
        # Generate feature names for the embedding dimensions
        embed_dim = cur_nlp_tr.shape[1]
        group_base_name = "_".join(feat_list)
        NLP_labels.extend([f"{group_base_name}_{text_enc_type}_{i}" for i in range(embed_dim)])
        
        # Stack horizontal results ensuring dtype
        NLP_train_total = np.hstack([NLP_train_total, cur_nlp_tr.astype(NUMPY_DTYPE)])
        NLP_test_total = np.hstack([NLP_test_total, cur_nlp_te.astype(NUMPY_DTYPE)])

    # 4. Final Feature Assembly
    coding_labels = NUM_labels + BIN_labels + OHE_labels + MHE_labels + NLP_labels
    
    # Concatenate using the specific global dtype
    x_train = np.hstack([NUM_train, BIN_train, OHE_train, MHE_train, NLP_train_total]).astype(NUMPY_DTYPE)
    
    if df_test.shape[0] > 0:
        x_test = np.hstack([NUM_test, BIN_test, OHE_test, MHE_test, NLP_test_total]).astype(NUMPY_DTYPE)
    else:
        x_test = 0

    # 5. Global Normalization (if requested)
    if is_global and actual_norm not in [None, "None"]:
        logger.info(f"  * Applying GLOBAL {actual_norm} to the full feature vector...")
        
        scalers = {
            "Standard": StandardScaler(),
            "MinMax": MinMaxScaler(),
            "MinMaxOne": MinMaxScaler(feature_range=(-1, 1)),
            "MaxAbs": MaxAbsScaler(),
            "RobustScaler": RobustScaler()
        }
        
        # Fallback to StandardScaler if name is unrecognized
        global_scaler = scalers.get(actual_norm, StandardScaler())
        
        x_train = global_scaler.fit_transform(x_train).astype(NUMPY_DTYPE)
        if isinstance(x_test, np.ndarray):
            x_test = global_scaler.transform(x_test).astype(NUMPY_DTYPE)
            
        # Persistence: save the global scaler for future inference
        scaler_filename = f"global_scaler_{subversion}.joblib"
        save_path = os.path.join(yaml_dict["deps"]["model"]["model_path"], scaler_filename)
        joblib.dump(global_scaler, save_path)
        logger.info(f"  * Global scaler saved: {scaler_filename}")

    # 6. Label Extraction and Conversion
    def _extract_labels(df):
        label_cols = df.columns[df.columns.str.startswith('Label')].to_list()
        if not label_cols:
            return 0
        
        # Method: Direct conversion to integer without using .replace()
        # This is faster and avoids the "FutureWarning: Downcasting behavior"
        return df[label_cols].astype(int).to_numpy()

    y_train = _extract_labels(df_train)
    y_test = _extract_labels(df_test) if df_test.shape[0] > 0 else 0

    return x_train, y_train, x_test, y_test, coding_labels
    

#::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
def func_encoding2(
    df_alarms,
    features,
    bincat_dict,
    binary_type="PlusMinusOne",
    normalization="Standard",
    split_idx="random",
    num_folds=5,
    text_enc="CNNmulti512",
    feats2keep=[],
    data_out_path=None,
    model_path=None,
    subversion="prueba",
):
    #::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    logger.info("Starting encoding")
    (
        binary_feats,
        numeric_feats,
        purely_categorical_feats,
        multiple_categorical_feats,
        nlp_feats,
    ) = features

    if type(split_idx) == str:
        split_idx_dict = func_idx_train_test(
            df_alarms, num_folds=num_folds, split_idx_type=split_idx
        )
    else:
        split_idx_dict = split_idx
        num_folds = int(len(split_idx_dict) / 2)

    if df_alarms.index.max() > (df_alarms.shape[0] - 1):
        df_alarms.reset_index(inplace=True, drop=True)

    x_train_list = []
    x_test_list = []
    y_train_list = []
    y_test_list = []
    idx_test_list = []
    df_train_list = []
    df_test_list = []
    coding_labels_C = []

    for kFold in range(num_folds):
        logger.info("  * Encoding Fold {}".format(kFold))

        df_train = df_alarms.loc[split_idx_dict["train{}".format(kFold)]]
        df_test = df_alarms.loc[split_idx_dict["test{}".format(kFold)]]

        x_train, y_train, x_test, y_test, coding_labels = coding_columns2(
            df_train,
            df_test,
            binary_feats,
            bincat_dict,
            binary_type,
            numeric_feats,
            normalization,
            purely_categorical_feats,
            multiple_categorical_feats,
            nlp_feats,
            text_enc,
            model_path,
            subversion,
        )

        x_train_list.append(x_train)
        x_test_list.append(x_test)
        y_train_list.append(y_train)
        y_test_list.append(y_test)
        idx_test_list.append(split_idx_dict["test{}".format(kFold)])
        df_train_list.append(df_train[feats2keep])
        df_test_list.append(df_test[feats2keep])
        coding_labels_C.append(coding_labels)

        logger.info(
            "   + Shape of training set (fold {}) is {}".format(
                kFold, x_train.shape
            )
        )
        logger.info(
            "   + Shape of test set (fold {}) is {}".format(
                kFold, x_test.shape
            )
        )

    coded_data = [
        x_train_list,
        x_test_list,
        y_train_list,
        y_test_list,
        idx_test_list,
        coding_labels_C,
        nlp_feats,
        df_train_list,
        df_test_list,
        binary_type,
        normalization,
        text_enc,
    ]

    if data_out_path != None:
        with open(data_out_path, "wb") as f:  # Python 3: open(..., "wb")
            pickle.dump(coded_data, f)

        logger.info("Coded dataframe saved to: {}".format(data_out_path))

    return coded_data



#::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
def func_idx_train_test(
    labels,
    split_idx_type: str = "stratified",
    num_folds: int = 5,
    split_idx_path: str = None,
    test_size: float = 0.2,
) -> Dict:
    """Create a train/test split based on parameters.

    Args:
        labels (_type_): Labels for the split. "stratified" accepts pd.Series, list and np.ndarray, while the other options also accept the number of labels (int).
        split_idx_type (str, optional): "stratified": Standard CV, "random": Random CV, and "sequential": Sequential split. Defaults to "stratified".
        num_folds (int, optional): Number of folds for CV. Only used in "stratified" and "random". Defaults to 5.
        split_idx_path (str, optional): Path to save split indexes. Defaults to None.
        test_size (float, optional): Test set size. Defaults to 0.2.

    Returns:
        Dict: Dictionary with Train and test indexes.
    """
    logger.info("Train / Test split")
    # import the dictionaries with train and text indices
    if split_idx_type == "stratified":

        if type(labels) in [list, np.ndarray]:
            labels = pd.Series(labels)

        logger.info("  * Stratified train / test split")
        list_index_True = list(labels[labels == True].index)
        list_index_False = list(labels[labels == False].index)

        random.shuffle(list_index_True)
        random.shuffle(list_index_False)

        size_fold_True = len(list_index_True) // num_folds
        size_fold_False = len(list_index_False) // num_folds

        size_folds_True = [
            (
                size_fold_True + 1
                if x < (len(list_index_True) % size_fold_True)
                else size_fold_True
            )
            for x in range(num_folds)
        ]
        size_folds_False = [
            (
                size_fold_False + 1
                if x < (len(list_index_False) % size_fold_False)
                else size_fold_False
            )
            for x in range(num_folds)
        ]

        index_folds_True = []
        index_folds_False = []

        split_idx_dict = {}

        index_total_set = set(range(labels.shape[0]))

        for kFold in range(num_folds):
            index_folds_True.append(
                list_index_True[
                    sum(size_folds_True[0:kFold]) : sum(
                        size_folds_True[0 : kFold + 1]
                    )
                ]
            )
            index_folds_False.append(
                list_index_False[
                    sum(size_folds_False[0:kFold]) : sum(
                        size_folds_False[0 : kFold + 1]
                    )
                ]
            )

        for kFold in range(num_folds):

            index_test = index_folds_True[kFold] + index_folds_False[kFold]
            # index_train = [x for x in range(df_alarms.shape[0]) if x not in  index_test]
            index_train = list(index_total_set - set(index_test))

            split_idx_dict["train{}".format(kFold)] = index_train
            split_idx_dict["test{}".format(kFold)] = index_test

    elif split_idx_type == "random":

        if type(labels) == int:
            num_patterns = labels
        else:
            num_patterns = len(labels)

        logger.info("  * Random train / test split")
        list_index = list(range(num_patterns))

        random.shuffle(list_index)

        size_fold = len(list_index) // num_folds

        size_folds = [
            size_fold + 1 if x < (len(list_index) % size_fold) else size_fold
            for x in range(num_folds)
        ]

        # index_folds = []
        print(size_folds)

        split_idx_dict = {}

        index_total_set = set(range(num_patterns))

        for kFold in range(num_folds):
            # index_folds.append(list_index[sum(size_folds[0:kFold]):sum(size_folds[0:kFold+1])])
            logger.info("   FOLD----")
            index_test = set(
                list_index[
                    sum(size_folds[0:kFold]) : sum(size_folds[0 : kFold + 1])
                ]
            )
            index_train = index_total_set - index_test

            split_idx_dict["train{}".format(kFold)] = list(index_train)
            split_idx_dict["test{}".format(kFold)] = list(index_test)

    elif split_idx_type == "sequential":
        if type(labels) == int:
            num_patterns = labels
        else:
            num_patterns = len(labels)

        list_index = list(range(num_patterns))

        split_idx_dict = {
            "train0": list_index[0 : int(num_patterns * (1 - test_size))],
            "test0": list_index[int(num_patterns * (1 - test_size)) :],
        }

    if split_idx_path != None:
        logger.info(
            "  * Saving Train / Test split to {}".format(split_idx_path)
        )
        with open(split_idx_path, "w") as fp:
            json.dump(split_idx_dict, fp, indent=2)

    return split_idx_dict
