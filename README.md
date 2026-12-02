# Robust Traffic Sign Recognition Using Deep Learning: A Comparative Analysis

**Course:** AAI-521: Computer Vision  
**Program:** Master of Science in Applied Artificial Intelligence  
**University:** University of San Diego (USD)  
**Project Status:**  Completed

## Project Overview

This project focuses on developing and comparing deep learning models for traffic sign classification using the German Traffic Sign Recognition Benchmark (GTSRB) dataset. The goal is to evaluate how accurately different models recognize traffic signs under normal and challenging visual conditions.

Two deep learning models will be compared:

- **Custom Convolutional Neural Network (CNN):** A model developed and trained from scratch.
- **MobileNetV2:** A pretrained model that will be fine-tuned using transfer learning.

The project will also examine how reduced lighting, motion blur, and image noise affect model performance. The results will help identify the strengths and limitations of each approach.

## Team Members

- Dina Othman
- Zinah Othman
- Christina Sadiq

## Final Project Notebook

The final combined notebook integrates dataset preparation,
custom CNN development, MobileNetV2 development, robustness
testing, and comparative analysis.

[View Final Combined Notebook](Final_Combined_Project_GTSRB.ipynb)

[Open in Google Colab](https://colab.research.google.com/github/Daynomoon/AAI-521-Computer-Vision-Final-Project/blob/main/Final_Combined_Project_GTSRB.ipynb)

## Dataset

**German Traffic Sign Recognition Benchmark (GTSRB)**

Dataset source: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign

The GTSRB dataset contains 51,839 labeled traffic sign images across 43 categories, including speed limits, warning signs, and regulatory signs.

The dataset includes:

- 39,209 training images
- 12,630 testing images
- 43 traffic sign classes
- Images with varying sizes, lighting conditions, and viewing angles

The original training dataset was divided into training and
validation sets using a group-aware splitting approach,
while the official test dataset was kept separate for
final evaluation.

The final dataset splits were:

- Training: 30,869 images
- Validation: 8,340 images
- Testing: 12,630 images

## Project Components

### 1. Dataset Preparation and Exploratory Data Analysis

- Load and explore the GTSRB dataset.
- Examine class distributions and image dimensions.
- Check for missing, duplicate, or corrupted data.
- Resize and normalize images.
- Prepare training, validation, and testing datasets.
- Explore data augmentation techniques.
- Create visualizations and document preprocessing steps.

### 2. Custom CNN Development and Evaluation

- Design and implement a custom CNN architecture.
- Train the model using the prepared dataset.
- Perform hyperparameter tuning to improve performance.
- Evaluate accuracy, precision, recall, and F1-score.
- Generate confusion matrices and training visualizations.
- Analyze model performance and limitations.

### 3. MobileNetV2 Development and Evaluation

- Implement a pretrained MobileNetV2 model.
- Apply transfer learning and fine-tuning.
- Train and optimize the model using the same dataset splits.
- Evaluate performance using the same metrics as the custom CNN.
- Generate confusion matrices and training visualizations.
- Analyze model performance and limitations.

### 4. Model Comparison and Robustness Testing

Both models will be compared based on:

- Accuracy
- Precision
- Recall
- F1-score
- Training performance
- Performance under reduced lighting
- Performance under motion blur
- Performance under image noise

The final comparison will identify which model performs better under normal and challenging conditions and discuss the reasons for the differences.

## Final Results

### Clean Test Performance

| Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 97.24% | 97.74% |
| Macro Precision | 97.02% | 96.97% |
| Macro Recall | 95.94% | 95.67% |
| Macro F1-Score | 96.38% | 96.00% |

### Robustness Performance

| Condition | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Clean Images | 97.24% | 97.74% |
| Reduced Brightness | 95.26% | 97.31% |
| Motion Blur | 95.47% | 96.29% |
| Gaussian Noise | 36.43% | 28.48% |

### Model Complexity

| Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Total Parameters | 428,779 | 2,313,067 |
| Epochs Completed | 30 | 24 |
| Training Time (min) | 28.95 | 38.46 |

### Key Findings

MobileNetV2 achieved higher clean test accuracy and better
performance under reduced brightness and motion blur.
The custom CNN achieved a higher macro F1-score, greater
resistance to Gaussian noise, and fewer parameters.

Both models demonstrated significant sensitivity to Gaussian
noise. Differences in preprocessing, training configurations,
and model selection criteria limit direct architectural
comparisons.

## Technologies

- Python
- Google Colab
- GitHub
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- OpenCV
- Scikit-learn

## Collaboration and Workflow

Google Colab will be used for developing and training the models, while GitHub will be used to organize project files and track contributions.

## Academic Use

This repository is intended for academic use as part of the University of San Diego's Master of Science in Applied Artificial Intelligence program.

## Repository Structure

- `Final_Combined_Project_GTSRB.ipynb`: final integrated notebook containing all project components and comparative analysis.
- `AI_521_Final_Project_7_1_GTSRB_.ipynb`: dataset preparation and exploratory data analysis.
- `02_Custom_CNN_Development_and_Evaluation.ipynb`: custom CNN development and evaluation.
- `notebooks/03_MobileNetV2_Development_and_Evaluation.ipynb`: MobileNetV2 transfer learning and evaluation.
- `Custom_CNN_Outputs.zip`: trained CNN models, training histories, evaluation metrics, and robustness results.
- `GTSRB_Preprocessing_Outputs.zip`: dataset splits, preprocessing settings, and exploratory visualizations.
- `src/mobilenetv2/`: MobileNetV2 code for data loading, model development, training, metrics, robustness tests, and plots.
- `scripts/`: command-line versions of the MobileNetV2 tuning and final run.
- `tests/`: tests for the MobileNetV2 code (`python -m pytest tests`).
- `reports/mobilenetv2/`: MobileNetV2 experimental results and report draft.
- `requirements.txt`: packages needed for the MobileNetV2 code.
- `README.md`: project overview, experimental results, repository documentation, and execution instructions.

  ## Running the Final Project

1. Open `Final_Combined_Project_GTSRB.ipynb` in Google Colab.
2. Select a GPU runtime.
3. Keep the following training controls set to False:

   - RETRAIN_CNN = False
   - RETRAIN_MOBILENET = False

4. Run all notebook cells in order.

The notebook automatically clones the project repository,
downloads the dataset, prepares the dataset splits, loads
saved experimental results, and generates the final model
comparisons.

The custom CNN checkpoint supports independent reevaluation.
MobileNetV2 displays previously saved experimental results
when retraining is disabled.

To train either model again, set its corresponding training
control to True.

### Reproducibility Note

The MobileNetV2 trained checkpoint is not currently included
in the repository. Independent MobileNetV2 reevaluation
requires the original checkpoint or model retraining.

## Running MobileNetV2

Open `notebooks/03_MobileNetV2_Development_and_Evaluation.ipynb` in Colab with a GPU runtime and run all cells. The notebook uses the split files from `GTSRB_Preprocessing_Outputs.zip` and the same brightness, motion blur, and noise settings as the custom CNN notebook, so both models are scored on the same images.

## AI Disclosure

AI tools were used for spell check, grammar, and code comments only.
