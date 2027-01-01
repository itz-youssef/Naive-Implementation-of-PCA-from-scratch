# Principal Component Analysis from Scratch | Naive Bayes Study

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

A mathematical ML experiment comparing raw features, feature selection and a NumPy implementation of Principal Component Analysis on categorical and numerical data.

## From linear algebra to implementation

1. Standardize features using the training mean and standard deviation.
2. Compute the covariance matrix, use `np.linalg.eigh` and order eigenvectors by eigenvalue.
3. Project samples onto the selected principal components.
4. Train Naive Bayes and compare with feature-selection and full-feature baselines.

The experiments use Mushroom classification (categorical inputs with ordinal encoding) and scikit-learn's Breast Cancer Wisconsin dataset (numerical inputs). Chi-square and mutual information are used for feature selection; CategoricalNB/GaussianNB are used as appropriate.

## Recorded notebook results

| Dataset | Baseline | Feature selection | Best PCA configuration |
|---|---:|---:|---:|
| Mushroom | 94.59% | 94.30% | 94.75% (21 components) |
| Breast Cancer | 94.15% | 94.15% | 92.98% (5 components) |

The notebook includes confusion matrices, classification reports and a discussion of interpretability versus dimensionality reduction.

## Reproduce the experiment

1. Clone this repository and open [`20230519-20230182.ipynb`](20230519-20230182.ipynb) in Jupyter or a hosted notebook environment.
2. Install the dependencies (prefer a fresh virtual environment):

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```
3. Place the Mushroom Classification CSV as `mushrooms.csv` alongside the notebook; the breast cancer data loads through scikit-learn.
4. Run the notebook from top to bottom.

## Interpretation and limitations

The component count is selected using test accuracy in the experiment; a validation set or nested cross-validation is needed for an unbiased final estimate. Ordinal category encoding also imposes artificial distances. No clinical use is intended.
