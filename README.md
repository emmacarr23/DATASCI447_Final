# Can Generative AI Models Make Radiologists’ Lives Easier?
## Conditional GAN for Chest X-Ray Image Generation and Classification

This project trains a conditonal GAN (CGAN) on the NIH chest X-ray dataset to generate synthetic images for two binary classes. The generated images are then used to augment the training data for a ResNet18 classifier. The final goal is to compare classifier performance when trained on real images only versus a real + sythetic image dataset.

### Workflow / Methodology
1. Download the NIH Chest X-ray dataset from Kaggle
2. Extract the image files and create a metadata CSV
3. Create binary labels (No finding or Disease)
4. Train a conditonal GAN using the binary labels
5. Generate synthetic images using the trained generator
6. Train a baseline ResNet18 classifier using only real images
7. Train an augmented ResNet18 classifier using real + synthetic images
8. Evaluate both classifiers using accuracy, F1 score, ROC-AUC

## Dataset

This project uses the NIH Chest X-ray dataset from Kaggle:

- Labels used: Finding Labels
- Binary classification setup:
  - No Finding → class 0
  - Any disease label → class 1

The dataset is incredibly large, so it is recommended to load the dataset into a Colab session instead of saving it locally.

## Requirements

This project was developed in Google Colab and uses GPU acceleration (A100). It is recommended to use some sort of GPU to run this project, otherwise it will take extremely long to train

Use `pip install -r requirements.txt` to install if running locally, or just run the cell with all of the imports in Colab

## How to Run
1. Open `CGAN_and_CLASSIFIERS.ipynb` in Google Colab
2. Enable GPU Runtime
3. Ensure that all paths are changed to save appropriately into your own Google Drive
4. Run the notebooks cells in order
5. After CGAN training, generate synthetic images and save to drive
6. Train and evaluate the baseline and augmented classifiers

## Results

The project compares two classifier settings:

| Model | Training Data | Accuracy | F1 Score | ROC-AUC |
|---|---|---:|---:|---:|
| Baseline ResNet18 | Real images only | 0.6147 | 0.7614 | 0.5014 |
| Augmented ResNet18 | Real + synthetic images | 0.6312 | 0.7596 | 0.6077 |

The notebook also prints confusion matrices for both models.

## Limitations
- The CGAN generates low-resolution 64 × 64 images, while the classifier uses 224 × 224 inputs.
- The binary disease label groups all non-`No Finding` conditions into one broad `Disease` class.
- Synthetic images may not fully capture the clinical quality or diversity of real chest X-rays.

## Future Improvements
- Training a higher-resolution GAN
- Using multi-label classification instead of binary classification
- Fine-tuning another layer of the ResNet model instead of just the classification head
- Use medical-imaging specific models instead of the standard ResNet18
