import numpy as np
import cv2
import tensorflow as tf
from skimage import io
from tensorflow.keras import backend as K


# ==================================================
# Custom Data Generator
# ==================================================
class DataGenerator(tf.keras.utils.Sequence):

    def __init__(
        self,
        ids,
        mask,
        batch_size=16,
        img_h=256,
        img_w=256,
        shuffle=True
    ):
        self.ids = ids
        self.mask = mask
        self.batch_size = batch_size
        self.img_h = img_h
        self.img_w = img_w
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        # Number of batches per epoch
        return int(np.floor(len(self.ids) / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]

        list_ids = [self.ids[i] for i in indexes]
        list_mask = [self.mask[i] for i in indexes]

        X, y = self.__data_generation(list_ids, list_mask)
        return X, y

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.ids))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __data_generation(self, list_ids, list_mask):

        X = np.empty((self.batch_size, self.img_h, self.img_w, 3), dtype=np.float32)
        y = np.empty((self.batch_size, self.img_h, self.img_w, 1), dtype=np.float32)

        for i in range(len(list_ids)):

            # paths are already absolute
            img_path = list_ids[i]
            mask_path = list_mask[i]

            img = io.imread(img_path)
            mask = io.imread(mask_path)

            # resize
            img = cv2.resize(img, (self.img_w, self.img_h))
            mask = cv2.resize(mask, (self.img_w, self.img_h))

            img = img.astype(np.float32)
            mask = (mask > 0).astype(np.float32)

            # standardize image
            img -= img.mean()
            img /= (img.std() + 1e-8)

            X[i] = img
            y[i] = np.expand_dims(mask, axis=2)

        return X, y


# ==================================================
# Prediction Function (Classification + Segmentation)
# ==================================================
def prediction(test_df, model_cls, model_seg):
    """
    test_df  : pandas DataFrame with column 'image_path'
    model_cls: classification model
    model_seg: segmentation model
    """

    image_id = []
    mask_pred = []
    has_mask = []

    for path in test_df.image_path:

        # read image
        img = io.imread(path)
        img = cv2.resize(img, (256, 256))
        img = img.astype(np.float32)

        # normalize
        img -= img.mean()
        img /= (img.std() + 1e-8)

        img = np.expand_dims(img, axis=0)

        # classification prediction
        cls_pred = model_cls.predict(img, verbose=0)

        # no tumor
        if np.argmax(cls_pred) == 0:
            image_id.append(path)
            has_mask.append(0)
            mask_pred.append(None)
            continue

        # segmentation prediction
        seg_pred = model_seg.predict(img, verbose=0)
        seg_mask = (seg_pred > 0.5).astype(np.uint8)

        image_id.append(path)
        has_mask.append(1 if seg_mask.sum() > 0 else 0)
        mask_pred.append(seg_mask)

    return image_id, mask_pred, has_mask


# ==================================================
# Loss Functions (Tversky & Focal Tversky)
# ==================================================
def tversky(y_true, y_pred, smooth=1e-6):
    y_true_pos = K.flatten(y_true)
    y_pred_pos = K.flatten(y_pred)

    true_pos = K.sum(y_true_pos * y_pred_pos)
    false_neg = K.sum(y_true_pos * (1 - y_pred_pos))
    false_pos = K.sum((1 - y_true_pos) * y_pred_pos)

    alpha = 0.7
    return (true_pos + smooth) / (
        true_pos + alpha * false_neg + (1 - alpha) * false_pos + smooth
    )


def tversky_loss(y_true, y_pred):
    return 1 - tversky(y_true, y_pred)


def focal_tversky(y_true, y_pred):
    gamma = 0.75
    pt_1 = tversky(y_true, y_pred)
    return K.pow((1 - pt_1), gamma)
