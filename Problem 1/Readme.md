# Pneumonia Detection using VGG16

## Overview

This project implements a **binary image classification system for pneumonia detection from chest X-ray images** using a pretrained **VGG16 convolutional neural network**.

The model classifies each chest X-ray image into one of two classes:

* **NORMAL**
* **PNEUMONIA**

The project uses **transfer learning** with VGG16 pretrained on ImageNet. The original classification layers of VGG16 are removed, and a custom binary classification head is added.

The notebook also addresses the class imbalance in the training dataset by assigning a **higher penalty to pneumonia classification errors**.

---

## Project Objective

The main objective of this project is to build a deep learning model capable of distinguishing between normal and pneumonia chest X-ray images.

The complete workflow consists of:

1. Mounting Google Drive
2. Importing required libraries
3. Loading the dataset
4. Creating a new validation set from the training data
5. Visualizing sample images
6. Image preprocessing
7. Image augmentation
8. Label encoding
9. Creating batch generators
10. Building a VGG16 transfer-learning model
11. Fine-tuning the final VGG16 layers
12. Training using binary cross-entropy
13. Applying a higher penalty to pneumonia samples
14. Plotting training and validation performance
15. Evaluating the model on the test dataset
16. Generating a classification report
17. Generating and visualizing a confusion matrix

---

# Dataset

The dataset contains two classes:

```text
NORMAL
PNEUMONIA
```

The original training dataset contains approximately:

| Class     |    Images |
| --------- | --------: |
| NORMAL    |     1,341 |
| PNEUMONIA |     3,875 |
| **Total** | **5,216** |

The original test dataset contains:

| Class     |  Images |
| --------- | ------: |
| NORMAL    |     234 |
| PNEUMONIA |     390 |
| **Total** | **624** |

There was also an original validation directory containing only a very small number of images. Instead of using that validation set, the notebook ignores it and creates a new validation set from the training dataset.

---

# Dataset Split

The notebook uses `train_test_split()` to divide the original training dataset into:

* **80% training**
* **20% validation**

The split uses:

```python
test_size=0.20
```

and:

```python
stratify=train_labels
```

### Why Stratification?

The dataset is imbalanced because there are significantly more pneumonia images than normal images.

Using:

```python
stratify=train_labels
```

ensures that the approximate class distribution is preserved in both the training and validation sets.

The original test dataset is kept completely separate and is not used during training.

The resulting workflow is:

```text
Original Training Data
        |
        |---- 80% Training
        |
        |---- 20% Validation

Original Test Data
        |
        |---- Final Testing
```

The original validation folder is therefore not used.

---

# Google Drive

The notebook is designed to run in Google Colab and mounts Google Drive using:

```python
from google.colab import drive

drive.mount('/content/drive')
```

The dataset is expected to be located at:

```text
/content/drive/MyDrive/problemds/
```

with the following structure:

```text
problemds/
│
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
│
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

---

# Required Libraries

The notebook uses several Python and machine learning libraries.

### Python Libraries

```python
os
math
numpy
random
PIL
```

These are used for:

* File handling
* Mathematical calculations
* Numerical operations
* Random augmentation
* Image processing

### TensorFlow / Keras

The notebook uses:

```python
tensorflow.keras
```

including:

* VGG16
* Sequential
* Dense
* Dropout
* Input
* GlobalAveragePooling2D
* Adam
* EarlyStopping
* ModelCheckpoint

### Scikit-learn

The project uses:

```python
sklearn
```

for:

* Train/validation splitting
* Shuffling
* Classification report
* Confusion matrix

### Visualization

The notebook uses:

```python
matplotlib
seaborn
```

to visualize:

* Sample X-ray images
* Training/validation curves
* Confusion matrix

---

# Data Visualization

Before training, the notebook randomly selects 10 images from the training dataset.

The images are displayed in a:

```text
2 × 5
```

grid.

Each image is resized to:

```text
128 × 128
```

and its corresponding class label is displayed.

This allows visual inspection of the dataset before model training.

---

# Image Preprocessing

The model expects images with a size of:

```python
IMAGE_SIZE = 128
```

Therefore every image is resized to:

```text
128 × 128 × 3
```

The three channels represent RGB.

---

# Image Normalization

Pixel values originally range approximately from:

```text
0 - 255
```

The notebook normalizes them to:

```text
0 - 1
```

using:

```python
image = image / 255.0
```

This makes the numerical input more suitable for neural network training.

---

# Data Augmentation

Training images use augmentation through the `augment_image()` function.

The notebook applies:

### Random Brightness

Brightness is randomly changed using:

```python
random.uniform(0.8, 1.2)
```

This allows the model to see images with slightly different brightness levels.

### Random Contrast

Contrast is also randomly changed using:

```python
random.uniform(0.8, 1.2)
```

### Horizontal Flip

The image has a 50% chance of being horizontally flipped.

The purpose of augmentation is to increase the variety of training examples and help the model generalize better to unseen images.

---

# Validation Preprocessing

Validation images are **not augmented**.

The notebook uses:

```python
open_images_no_aug()
```

for validation images.

Validation images are only:

1. Resized
2. Converted to arrays
3. Normalized to the range 0-1

This is important because validation data should represent the actual data distribution rather than artificially modified images.

---

# Label Encoding

The project uses binary labels:

```python
label_mapping = {
    'NORMAL': 0,
    'PNEUMONIA': 1
}
```

Therefore:

```text
NORMAL      → 0
PNEUMONIA   → 1
```

The `encode_label()` function converts the text labels into numerical labels that can be processed by the neural network.

---

# Data Generators

The notebook uses custom Python generators to load images in batches instead of loading the entire training dataset into memory repeatedly.

The training generator returns:

```text
images
labels
sample weights
```

The validation generator returns:

```text
images
labels
```

The batch size used during training is:

```python
batch_size = 20
```

---

# Sample Weight / Penalty Strategy

The training dataset is imbalanced.

There are approximately:

```text
3,875 PNEUMONIA
1,341 NORMAL
```

Therefore pneumonia images occur roughly three times as frequently as normal images.

However, this project specifically prioritizes detecting pneumonia and therefore assigns a higher loss penalty to pneumonia samples.

The training generator uses:

```python
batch_weights = np.array([
    1.0 if label == 0 else 1.5
    for label in batch_labels
], dtype=np.float32)
```

This means:

```text
NORMAL      → weight 1.0
PNEUMONIA   → weight 1.5
```

Therefore, an error involving a pneumonia sample contributes more strongly to the training loss.

### Important

The notebook initially contains:

```python
class_weights = {
    0: 1.0,
    1: 1.5
}
```

but the actual training does **not** pass this dictionary through `class_weight` in `model.fit()`.

Instead, the penalty is implemented through the third value returned by the training generator:

```python
yield batch_images, batch_labels, batch_weights
```

This is necessary because the notebook uses a Python generator, and Keras does not support the `class_weight` argument with this type of generator.

---

# VGG16 Transfer Learning

The main model is based on:

```python
VGG16
```

with ImageNet pretrained weights.

The model is created using:

```python
VGG16(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet"
)
```

### Why `include_top=False`?

The original VGG16 classification layers are removed.

This allows the pretrained convolutional feature extractor to be used with a new classification head designed specifically for the pneumonia detection task.

---

# Freezing VGG16 Layers

Initially, all VGG16 layers are frozen:

```python
for layer in base_model.layers:
    layer.trainable = False
```

This prevents the pretrained feature extraction layers from being modified during the initial training process.

---

# Fine-Tuning

The final five VGG16 layers are then unfrozen:

```python
for layer in base_model.layers[-5:]:
    layer.trainable = True
```

This allows the later feature extraction layers to adapt to chest X-ray features.

This approach is called **fine-tuning**.

The earlier VGG16 layers remain frozen because they generally learn more generic visual features, while the later layers can be adapted to the specific medical imaging task.

---

# Custom Classification Head

After VGG16, the notebook adds:

```text
GlobalAveragePooling2D
        ↓
Dropout(0.5)
        ↓
Dense(128, ReLU)
        ↓
Dropout(0.3)
        ↓
Dense(1, Sigmoid)
```

---

# Global Average Pooling

The notebook uses:

```python
GlobalAveragePooling2D()
```

instead of flattening the entire feature map.

This reduces the number of parameters passed to the fully connected layers and produces a compact feature representation.

---

# Dropout

Two dropout layers are used.

### First Dropout

```python
Dropout(0.5)
```

50% dropout is applied after global average pooling.

### Second Dropout

```python
Dropout(0.3)
```

30% dropout is applied after the 128-neuron dense layer.

Dropout helps reduce overfitting by randomly disabling neurons during training.

---

# Dense Layer

The first custom fully connected layer contains:

```python
Dense(128, activation="relu")
```

The ReLU activation function is used to introduce non-linearity into the model.

---

# Binary Classification Output

Because this is a binary classification problem, the final layer is:

```python
Dense(1, activation="sigmoid")
```

The sigmoid function produces a probability between 0 and 1.

The prediction can be interpreted as:

```text
Probability close to 0 → NORMAL
Probability close to 1 → PNEUMONIA
```

A threshold of:

```text
0.5
```

is used during testing.

Therefore:

```text
prediction < 0.5 → NORMAL
prediction ≥ 0.5 → PNEUMONIA
```

---

# Model Compilation

The model uses the Adam optimizer:

```python
Adam(learning_rate=5e-5)
```

The learning rate is:

```text
0.00005
```

A small learning rate is appropriate for fine-tuning a pretrained network because large updates could damage useful pretrained features.

---

# Loss Function

The notebook uses:

```python
binary_crossentropy
```

because this is a binary classification problem.

Binary cross-entropy measures the difference between the predicted probability and the actual binary label.

The model therefore uses:

```python
loss="binary_crossentropy"
```

---

# Evaluation Metric

The model uses:

```python
binary_accuracy
```

as its training and validation accuracy metric.

---

# Early Stopping

The notebook uses:

```python
EarlyStopping
```

with:

```python
monitor="val_binary_accuracy"
```

The model monitors validation accuracy.

The patience is:

```python
patience=5
```

This means training can stop if validation accuracy does not improve for five consecutive epochs.

The option:

```python
restore_best_weights=True
```

ensures that the model returns to the weights from the epoch with the best validation accuracy.

---

# Model Checkpoint

The notebook uses:

```python
ModelCheckpoint
```

to save the best model.

The saved file is:

```text
best_model.keras
```

Only the model with the best validation binary accuracy is saved.

---

# Training Configuration

The training configuration is:

```text
Image Size       : 128 × 128
Batch Size       : 20
Maximum Epochs   : 30
Optimizer        : Adam
Learning Rate    : 0.00005
Loss             : Binary Cross-Entropy
Metric           : Binary Accuracy
```

The number of training and validation steps is calculated using:

```python
math.ceil()
```

so that all available images are included.

---

# Training and Validation Curves

After training, the notebook plots:

### Accuracy

* Training accuracy
* Validation accuracy

### Loss

* Training loss
* Validation loss

The plot helps identify:

* Learning progress
* Convergence
* Overfitting
* Underfitting
* Differences between training and validation performance

The notebook uses:

```python
history.history['binary_accuracy']
```

and:

```python
history.history['val_binary_accuracy']
```

because the model uses binary classification.

---

# Test Evaluation

The test dataset is kept separate from the training and validation data.

Test images are loaded without augmentation using:

```python
open_images_no_aug(test_paths)
```

The model then produces a sigmoid probability for every test image.

---

# Converting Predictions

The model outputs probabilities.

For example:

```text
0.12
0.31
0.72
0.95
```

These probabilities are converted into binary predictions using:

```python
test_predictions >= 0.5
```

Therefore:

```text
0.12 → NORMAL
0.31 → NORMAL
0.72 → PNEUMONIA
0.95 → PNEUMONIA
```

The predictions are flattened into a one-dimensional array using:

```python
.astype(int).flatten()
```

---

# Classification Report

The notebook generates a classification report using:

```python
classification_report()
```

The report provides metrics for both classes:

* Precision
* Recall
* F1-score
* Support

### Precision

Precision measures how many samples predicted as a particular class actually belong to that class.

### Recall

Recall measures how many actual samples of a class were correctly detected.

For this project, **Pneumonia recall is particularly important** because false-negative pneumonia predictions are clinically undesirable.

### F1-score

F1-score combines precision and recall.

### Support

Support represents the number of actual test samples belonging to each class.

---

# Confusion Matrix

The notebook also generates a confusion matrix.

The matrix compares:

```text
Actual Labels
        vs
Predicted Labels
```

The matrix has four important values:

```text
True Negative
False Positive
False Negative
True Positive
```

For this project:

```text
                  Predicted
                NORMAL  PNEUMONIA

Actual NORMAL      TN       FP

Actual PNEUMONIA   FN       TP
```

---

# Why False Negatives Matter

A **false negative** occurs when:

```text
Actual = PNEUMONIA
Predicted = NORMAL
```

This means the model failed to detect pneumonia.

Because pneumonia detection is the primary objective of the project, reducing false negatives is important.

This is also why the training pipeline gives pneumonia samples a higher penalty:

```text
NORMAL      → 1.0
PNEUMONIA   → 1.5
```

---

# Technologies Used

```text
Python
TensorFlow
Keras
VGG16
NumPy
Pillow
Scikit-learn
Matplotlib
Seaborn
Google Colab
Google Drive
```

---

# Model Architecture Summary

The final architecture can be summarized as:

```text
Input Image
128 × 128 × 3
       │
       ▼
   VGG16
ImageNet Weights
       │
       │
   Fine-tuned
 Final Layers
       │
       ▼
GlobalAveragePooling2D
       │
       ▼
   Dropout 0.5
       │
       ▼
 Dense 128
 ReLU
       │
       ▼
   Dropout 0.3
       │
       ▼
 Dense 1
 Sigmoid
       │
       ▼
NORMAL / PNEUMONIA
```

---

# Complete Workflow

```text
Chest X-ray Dataset
        │
        ▼
Load Dataset
        │
        ▼
80/20 Stratified Train/Validation Split
        │
        ├───────────────┐
        ▼               ▼
    Training        Validation
        │               │
        ▼               ▼
Augmentation       No Augmentation
        │               │
        └───────┬───────┘
                ▼
             VGG16
                │
                ▼
      Transfer Learning
                │
                ▼
        Fine-Tune Last
        VGG16 Layers
                │
                ▼
       Custom Classifier
                │
                ▼
       Sigmoid Output
                │
                ▼
      NORMAL / PNEUMONIA
                │
                ▼
       Test Dataset
                │
        ┌───────┴────────┐
        ▼                ▼
Classification       Confusion
   Report              Matrix
```

---

# Important Design Decisions

### 1. Binary Classification

The problem has only two classes, so the model uses:

```python
Dense(1, activation="sigmoid")
```

instead of a two-neuron softmax output.

### 2. Binary Cross-Entropy

Because the output is binary, the appropriate loss is:

```python
binary_crossentropy
```

### 3. Data Augmentation

Augmentation is applied only to training images.

Validation and test images are not augmented.

### 4. Transfer Learning

VGG16 pretrained on ImageNet is used instead of training a CNN completely from scratch.

### 5. Fine-Tuning

The final five VGG16 layers are made trainable to allow adaptation to the chest X-ray domain.

### 6. Pneumonia Penalty

Pneumonia samples receive a sample weight of `1.5`, while normal samples receive `1.0`.

### 7. Separate Test Set

The original test dataset is not used to train or validate the model.

---

# Limitations

This notebook is a machine-learning project and should not be interpreted as a clinically validated diagnostic system.

The notebook itself does not establish:

* Clinical validation
* External dataset validation
* Hospital deployment suitability
* Medical diagnostic reliability
* Generalization across different X-ray machines or hospitals

Performance should therefore be interpreted as experimental model performance on the provided dataset.

---

# Possible Future Improvements

Potential improvements include:

* Testing other pretrained architectures such as MobileNetV2 or EfficientNetB0
* Hyperparameter tuning
* Experimenting with different pneumonia penalty values
* Threshold optimization instead of always using 0.5
* More extensive augmentation
* Cross-validation
* ROC-AUC evaluation
* Precision-Recall curves
* Grad-CAM visualization
* Evaluation on an independent external dataset
* More systematic class-weight selection
* Model ensemble methods

---

# Conclusion

This project demonstrates a complete deep learning pipeline for **binary pneumonia detection from chest X-ray images**.

The system uses **VGG16 transfer learning**, image preprocessing, training augmentation, stratified train/validation splitting, fine-tuning, binary cross-entropy, and cost-sensitive sample weighting.

The final model produces a probability for pneumonia and is evaluated using a classification report and confusion matrix, allowing performance to be examined beyond simple accuracy.
