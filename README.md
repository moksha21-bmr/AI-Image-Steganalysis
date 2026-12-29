# AI-Based Image Steganalysis Using Deep Learning

## 1. Project Overview

Image steganography is the technique of hiding secret information inside digital images. Steganalysis is the process of analysing images to identify whether hidden information may be present.

This project explores machine learning and deep learning techniques for image steganalysis using JPEG images from the ALASKA2 dataset.

The project investigates whether statistical, JPEG-domain and spatial residual features can distinguish cover images from stego images and classify different embedding methods.

**Important:** The experiments completed so far did not achieve reliable classification performance. This project documents the experimental approaches, evaluation results and limitations rather than claiming a successful detector.

## 2. Objectives

- Understand image steganalysis using practical experiments.
- Explore JPEG Discrete Cosine Transform (DCT) coefficients.
- Extract statistical and co-occurrence features from JPEG images.
- Investigate spatial residual features using high-pass filters.
- Build and evaluate a CNN-based classification model.
- Evaluate generalisation using source-grouped validation.
- Compare experimental results and identify limitations.

## 3. Dataset

**Dataset:** ALASKA2 Image Steganalysis Challenge

A balanced experimental subset was prepared with:

| Class | Images |
|---|---:|
| Cover | 100 |
| JMiPOD | 100 |
| JUNIWARD | 100 |
| UERD | 100 |
| **Total** | **400** |

Image dimensions: 512 × 512 pixels.

### Dataset splitting

The subset was divided using source-separated splitting:

- Training: 320 images (80 source IDs)
- Validation: 80 images (20 source IDs)
- Each class: 80 training and 20 validation images
- No source ID overlap between training and validation.

Source-separated splitting helps reduce the risk of related versions of the same original image appearing in both sets.

The dataset itself is not included in this repository. Obtain it through its original authorised source and prepare the required folder structure before running the experiments.

## 4. Methodology

### A. CNN-based classification

A custom CNN architecture, named `SteganalysisCNNV2`, was developed.

Main components:

- Fixed high-pass filtering layer.
- Convolutional feature extraction.
- Batch normalisation and ReLU activation.
- Residual blocks.
- Adaptive average pooling.
- Fully connected classification layer.

Architecture details:

- 4 high-pass filters applied across RGB channels.
- 12 filtered input channels.
- Convolutional stages with 32, 64 and 128 channels.
- 4 output classes.
- Approximately 622,640 parameters.

### B. JPEG DCT histogram features

JPEG quantised DCT coefficients were extracted using `jpegio`.

- Analysed the luminance (Y) component.
- Divided coefficients into 8 × 8 blocks.
- Excluded the DC coefficient.
- Analysed 63 AC frequency positions.
- Constructed 11-bin histograms for each frequency.

Total: 693 features per image.

### C. JPEG co-occurrence features

Investigated differences between neighbouring JPEG block coefficients.

- Horizontal and vertical neighbouring-block differences.
- Difference values clipped to the range [-5, 5].
- 11-bin histograms for each direction and frequency.

Total: 1,386 features per image.

### D. Selected-frequency co-occurrence

A subset of 15 JPEG frequency positions was selected for further analysis.

Total: 330 features per image.

### E. Joint directional co-occurrence

An experimental joint histogram was constructed from horizontal and vertical neighbouring-block coefficient differences.

- 15 selected frequency positions.
- 121 joint histogram bins per frequency.

Total: 1,815 features per image.

This is an experimental feature design and should not be interpreted as a canonical Spatial Rich Model (SRM) implementation.

### F. Spatial residual analysis

High-pass filters were applied to grayscale images to investigate residual patterns.

Three filters were used:

- Laplacian filter.
- Horizontal filter.
- Vertical filter.

Residual values were clipped to [-10, 10] and represented using 21-bin histograms.

Total: 63 features per image.

## 5. Experimental Results

### Four-class classification

| Experiment | Evaluation | Accuracy |
|---|---|---:|
| CNN V2 | Earlier validation run | 24.93% |
| JPEG DCT histogram | Validation | 21.25% |
| JPEG co-occurrence | Validation | 21.25% |
| Selected-frequency co-occurrence | Validation | 26.25% |
| Joint directional co-occurrence | Validation | 22.50% |
| JPEG co-occurrence | 5-fold GroupKFold balanced accuracy | 27.50% |

The four classes were Cover, JMiPOD, JUNIWARD and UERD. For a balanced four-class problem, chance-level accuracy is 25%.

### Binary classification and residual experiments

| Experiment | Evaluation | Accuracy | Balanced Accuracy |
|---|---|---:|---:|
| Joint co-occurrence | 5-fold GroupKFold | 75.00% | 50.00% |
| Residual standard deviation | 5-fold GroupKFold | 50.62% | 50.62% |
| Residual histogram | 5-fold GroupKFold | 75.00% | 50.00% |

The two 75% accuracy results came from models predicting every sample as Stego. Since the binary dataset contained 25% Cover and 75% Stego images, this did not demonstrate successful detection.

### Residual paired analysis

A separate paired analysis compared Cover and JMiPOD versions of the same source images:

- 80 source pairs analysed.
- Residual standard deviation increased in 78 pairs.
- Average difference: approximately 0.2472.

This was a paired diagnostic analysis, not a blind image-classification result.

## 6. Key Findings

- The tested CNN did not learn reliable four-class discrimination.
- Basic JPEG DCT histograms provided limited class separation.
- Co-occurrence features did not produce reliable classification.
- Selected frequencies did not substantially improve performance.
- Joint directional histograms did not provide useful binary detection.
- Residual histogram features achieved 50% balanced accuracy in binary evaluation.
- Ordinary accuracy alone can be misleading when class distributions are imbalanced.
- Source-grouped validation is important when images originate from the same original source.

## 7. Limitations

- The experiments used a 400-image subset rather than the complete ALASKA2 training dataset.
- The validation set was relatively small.
- The tested feature representations and model configurations were not sufficient to learn reliable steganographic patterns.
- Some exploratory feature-selection results may be affected by feature-selection leakage across cross-validation folds.
- The results should not be interpreted as evidence of a production-ready steganalysis system.

## 8. Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- OpenCV
- jpegio
- Matplotlib
- Google Colab
- Google Drive

## 9. Project Structure

The project contains the following main artefacts:

```text
01_Image_Steganalysis/
├── models/
│   ├── steganalysis_v2_1000_batches.pth
│   ├── jpeg_dct_features_v1.npz
│   ├── jpeg_cooccurrence_features_v1.npz
│   ├── jpeg_joint_cooccurrence_features_v1.npz
│   ├── residual_histogram_cv_results.csv
│   ├── residual_histogram_features.npz
│   └── final_experiment_comparison.csv
├── dataset_manifest.csv
└── README.md
```

Additional checkpoint and experiment files may also be present in the models directory.

## 10. Running the Project

The experiments were developed in Google Colab.

1. Open the project notebook in Google Colab.
2. Mount Google Drive.
3. Prepare the authorised ALASKA2 dataset subset.
4. Install the required Python libraries.
5. Load the dataset manifest.
6. Run the feature extraction and model evaluation sections.
7. Review the experiment outputs and saved results.

Example library installation:

```bash
pip install numpy pandas scikit-learn opencv-python jpegio matplotlib
```

Install a compatible PyTorch version separately according to the available Colab runtime.

## 11. Future Improvements

- Evaluate on a larger and more diverse dataset.
- Investigate richer JPEG-domain statistical representations.
- Explore established steganalysis feature extraction methods.
- Improve model training and class-balanced evaluation.
- Test robustness across different image sources and processing conditions.
- Compare deep learning and traditional machine learning approaches under consistent evaluation protocols.

## 12. Conclusion

This project provided practical experience in image steganalysis, JPEG coefficient analysis, feature engineering, CNN development and model evaluation.

Although the investigated approaches did not achieve reliable detection performance, the experiments helped identify limitations in the tested feature representations and classification methods.

The project demonstrates an experimental machine learning workflow, including data preparation, model development, evaluation, result comparison and documentation.
