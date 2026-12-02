# MADlens X-Ray Image Classifier

## Musculoskeletal Abnormality Detection CNN Project

MADlens is a prototype X-ray image classifier built to detect **normal vs. abnormal** musculoskeletal X-ray cases using a convolutional neural network with Tensorflow.

The purpose of this project is to explore how computer vision could help save time, support radiologists in identifying abnormalities, and potentially flag cases that may need closer review.

---

## Model / Architecture

* Used **MobileNetV2**, a lightweight pretrained CNN, as a frozen feature extractor.
* Trained the model to distinguish between **normal** and **abnormal** X-ray cases.
* Applied **class weighting** to reduce bias toward the majority class.
* Used slight **data augmentation** to help reduce overfitting.
* Implemented **Early Stopping** and **Learning Rate Reduction** while monitoring validation AUC.
* Used **AUC instead of accuracy** as a key metric because it gives a more informative view of performance when classes are imbalanced.
* Evaluated multiple **decision thresholds** to explore the trade-off between recall and precision.
* Generated **Grad-CAM** visualizations for selected correctly classified validation images.

---

## Dataset

This project uses **MURA: MSK X-rays** from the Stanford University Center for Artificial Intelligence in Medicine and Imaging (AIMI).

MURA contains over **40,000 bone X-ray images** labeled as either **normal** or **abnormal**. The dataset includes the following body parts:

* Elbow
* Finger
* Forearm
* Hand
* Humerus
* Shoulder
* Wrist

Abnormalities may include fractures, dislocations, post-surgical hardware, and other findings.

The raw images and CSV files are **not included** in this repository.

To access the dataset, visit: [MURA: MSK X-rays](https://aimi.stanford.edu/datasets/mura-msk-xrays)

> Access requires agreeing to Stanford's Research Use Agreement.

---

## Results and Findings

These results come from a new prototype training run on the MURA validation set, containing **3,197 images**. The best weights were restored by early stopping. The saved model and results are stored locally in `evaluation_runs/`, which is not tracked by Git.

### Evaluation at the Default Threshold

The following Keras evaluation uses the default **0.50** decision threshold for accuracy, precision, and recall. Loss and AUC are calculated from model scores.

| Metric | Value |
| --- | ---: |
| Accuracy | 75.1% |
| AUC | 0.825 |
| Loss | 0.516 |
| Precision | 0.795 |
| Recall | 0.646 |

### Decision Threshold Sweep

Lowering the threshold increases recall and reduces precision in this run: the model identifies more abnormal images but also produces more false positives. **0.40** is used for the classification report and body-part evaluation below.

| Threshold | Accuracy | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.30 | 65.6% | 0.591 | 0.909 | 0.717 |
| 0.35 | 70.2% | 0.639 | 0.864 | 0.735 |
| 0.40 | 72.8% | 0.685 | 0.798 | 0.737 |
| 0.45 | 74.5% | 0.739 | 0.722 | 0.730 |
| 0.50 | 75.1% | 0.795 | 0.646 | 0.713 |

### Classification Report at 0.40

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Normal | 0.78 | 0.66 | 0.72 | 1,667 |
| Abnormal | 0.69 | 0.80 | 0.74 | 1,530 |
| Overall accuracy | | | 0.73 | 3,197 |

At 0.40, the model missed **309 of 1,530 abnormal images** and incorrectly flagged **561 of 1,667 normal images** as abnormal.

### Body Part Performance at 0.40

| Body Part | Images | Normal | Abnormal | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forearm | 301 | 150 | 151 | 80.4% | 0.843 | 0.748 | 0.793 |
| Wrist | 659 | 364 | 295 | 76.0% | 0.702 | 0.807 | 0.751 |
| Elbow | 465 | 235 | 230 | 75.7% | 0.751 | 0.761 | 0.756 |
| Humerus | 288 | 148 | 140 | 74.3% | 0.685 | 0.871 | 0.767 |
| Hand | 460 | 271 | 189 | 72.8% | 0.684 | 0.630 | 0.656 |
| Finger | 461 | 214 | 247 | 70.1% | 0.691 | 0.798 | 0.741 |
| Shoulder | 563 | 285 | 278 | 63.9% | 0.585 | 0.924 | 0.717 |

Performance varied across body parts. In this run, hand images had the lowest abnormal recall, while shoulder images had the lowest accuracy and precision. These differences suggest that a single binary classifier may not perform equally well across all body parts.

### Evaluation Limits

The results are **image-level**: individual X-rays are evaluated using labels derived from their study paths. The validation set is used during training for early stopping and learning-rate adjustments and is also used to compare thresholds; it is not an independent final test set. A new training run may produce different results, and this project does not establish clinical effectiveness.

---

## Future Improvements

* Fine-tune the model by unfreezing part of the MobileNetV2 backbone.
* Add a model or preprocessing step to classify the seven body parts before abnormality detection.
* Test separate thresholds for each body part.
* Explore additional medical imaging datasets.
* Expand beyond X-rays to other scan types, such as CT or MRI, if appropriate datasets are available.

---

## Reproducing the Project

### Requirements

* Python **3.11.15**
* TensorFlow
* Pandas
* NumPy
* Other dependencies listed in `requirements.txt`

### Setup

1. Obtain the MURA dataset from Stanford AIMI.
2. Arrange the extracted dataset in the project root as shown below. The code expects the folder to be named `MURA-v1.1_files` and rewrites paths beginning with `MURA-v1.1/` to use that name:

   ```text
   MADlens/
   ├── main.py
   ├── main.ipynb
   └── MURA-v1.1_files/
       ├── train_image_paths.csv
       ├── valid_image_paths.csv
       ├── train/
       └── valid/
   ```

   If your extracted folder has a different name or extra nesting, rename or reorganize it, or update `DATA_ROOT` and `fix_path()` in the code.
3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Running the Project

The recommended option is to use the notebook for readability:

```bash
jupyter notebook main.ipynb
```

You can also run the Python script directly:

```bash
python main.py
```

Both commands train a new model and save its model and evaluation files in a uniquely named directory under `evaluation_runs/`. Results can vary between runs. MobileNetV2 ImageNet weights may need to be downloaded when the model is first initialized. Change `REPORTING_THRESHOLD` near the top of the script or notebook to set the threshold used for the classification report, body-part evaluation, confusion matrix, and Grad-CAM example selection.
