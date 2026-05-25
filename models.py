from keras.layers import (
    Input,
    Dense,
    Concatenate,
    Conv1D,
    Flatten,
    Dropout,
    MaxPooling1D,
)
from keras.models import Model
from keras.layers import Lambda
import tensorflow as tf


def build_multimodal(face_dim, motion_steps, physio_steps, num_classes):

    # ------------------ FACE BRANCH ------------------
    face_input = Input(shape=(face_dim, 1), name="face_input")

    x1 = Conv1D(64, 3, activation="relu")(face_input)
    x1 = MaxPooling1D(2)(x1)
    x1 = Conv1D(128, 3, activation="relu")(x1)
    x1 = MaxPooling1D(2)(x1)
    x1 = Flatten()(x1)
    x1 = Dense(64, activation="relu")(x1)

    face_out = Dense(num_classes, activation="softmax", name="face_softmax")(x1)

    # ------------------ MOTION BRANCH ------------------
    motion_input = Input(shape=(motion_steps, 1), name="motion_input")

    x2 = Conv1D(64, 3, activation="relu")(motion_input)
    x2 = MaxPooling1D(2)(x2)
    x2 = Conv1D(128, 3, activation="relu")(x2)
    x2 = MaxPooling1D(2)(x2)
    x2 = Flatten()(x2)
    x2 = Dense(64, activation="relu")(x2)

    motion_out = Dense(num_classes, activation="softmax", name="motion_softmax")(x2)

    # ------------------ PHYSIO BRANCH ------------------
    physio_input = Input(shape=(physio_steps, 1), name="physio_input")

    x3 = Conv1D(64, 3, activation="relu")(physio_input)
    x3 = Flatten()(x3)
    x3 = Dense(64, activation="relu")(x3)

    physio_out = Dense(num_classes, activation="softmax", name="physio_softmax")(x3)

    # ------------------ WEIGHTED FUSION ------------------
    def weighted_fusion(inputs):
        p_face, p_motion, p_physio = inputs

        w_face = 0.4
        w_motion = 0.3
        w_physio = 0.3

        return w_face * p_face + w_motion * p_motion + w_physio * p_physio

    weighted_out = Lambda(weighted_fusion, name="weighted_fusion")(
        [face_out, motion_out, physio_out]
    )

    # ------------------ MAJORITY VOTING ------------------
    def majority_voting(inputs):
        p_face, p_motion, p_physio = inputs

        pred_face = tf.argmax(p_face, axis=1)
        pred_motion = tf.argmax(p_motion, axis=1)
        pred_physio = tf.argmax(p_physio, axis=1)

        votes = tf.stack([pred_face, pred_motion, pred_physio], axis=1)

        # mode (majority)
        def vote_fn(v):
            return tf.math.bincount(v, minlength=num_classes)

        counts = tf.map_fn(vote_fn, votes, dtype=tf.int32)
        majority = tf.argmax(counts, axis=1)

        return tf.one_hot(majority, depth=num_classes)

    majority_out = Lambda(majority_voting, name="majority_voting")(
        [face_out, motion_out, physio_out]
    )

    # ------------------ HYBRID FUSION ------------------
    def hybrid_fusion(inputs):
        weighted, majority = inputs

        w_pred = tf.argmax(weighted, axis=1)
        m_pred = tf.argmax(majority, axis=1)

        final = tf.where(tf.equal(w_pred, m_pred), w_pred, m_pred)

        return tf.one_hot(final, depth=num_classes)

    final_out = Lambda(hybrid_fusion, name="hybrid_output")(
        [weighted_out, majority_out]
    )

    model = Model(inputs=[face_input, motion_input, physio_input], outputs=final_out)

    return model


def build_multimodal_model(face_dim, motion_steps, physio_steps, num_classes):

    # ------------------ FACE BRANCH ------------------
    face_input = Input(shape=(face_dim, 1), name="face_input")

    x1 = Conv1D(64, kernel_size=3, activation="relu")(face_input)
    x1 = MaxPooling1D(pool_size=2)(x1)

    x1 = Conv1D(128, kernel_size=3, activation="relu")(x1)
    x1 = MaxPooling1D(pool_size=2)(x1)

    x1 = Flatten()(x1)
    x1 = Dense(64, activation="relu")(x1)

    # ------------------ MOTION BRANCH ------------------
    motion_input = Input(shape=(motion_steps, 1), name="motion_input")

    x2 = Conv1D(64, 3, activation="relu")(motion_input)
    x2 = MaxPooling1D(2)(x2)

    x2 = Conv1D(128, 3, activation="relu")(x2)
    x2 = MaxPooling1D(2)(x2)

    x2 = Flatten()(x2)
    x2 = Dense(64, activation="relu")(x2)

    # ------------------ PHYSIO BRANCH ------------------
    physio_input = Input(shape=(physio_steps, 1), name="physio_input")

    x3 = Conv1D(64, kernel_size=3, activation="relu")(physio_input)
    x3 = Flatten()(x3)
    x3 = Dense(64, activation="relu")(x3)

    # ------------------ FUSION ------------------
    fused = Concatenate()([x1, x2, x3])

    x = Dense(128, activation="relu")(fused)
    x = Dropout(0.4)(x)
    x = Dense(64, activation="relu")(x)

    output = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=[face_input, motion_input, physio_input], outputs=output)

    return model
