# 1. Application

## 1.1 Problem

We attempt to classify breast masses as either **benign** (non-cancerous) or **malignant** (cancerous), using parameters measured from images of tissues. This is a **binary classification** problem.

## 1.2 Why it matters

Breast cancer is very common among women, and early detection of cancer increases a patient’s survival rate. Usually, the first test done is the **Fine Needle Aspirate (FNA)**, where a cytopathologist examines the cells on a slide, which makes evaluation heavily dependent on the cytopathologist’s level of training and experience. Measuring cell features from a digital image of the FNA sample is possible, as demonstrated by the creators of our dataset (Wolberg, Street and Mangasarian, 1994).

## 1.3 What the system does

The system takes **30 numeric measurements** of the cell nuclei in one FNA image and outputs a value between 0 and 1, the network's estimate that the mass is malignant (malignant if the value is at least 0.5). It is **decision support**: a second opinion for the specialist, not a replacement for one.

## 1.4 Success criteria

The most severe error is a **false negative**, i.e., labeling a malignant mass as benign, as this will result in a delay in medical treatment. We therefore report:

- overall **accuracy**;
- **recall on the malignant class**, i.e. the percentage of correctly identified malignant tumors;
- the **confusion matrix**.

The system will need to do better than the “majority baseline” model which always answers “benign” (62.7%). The hybrid model is evaluated in the same way, and on the same data partitions, as the plain neural network of Part 1 (see [Section: Hybrid technique and evaluation]).

## 1.5 Why this problem suits soft computing

Neural networks learn by example, and here we cannot define precise rule based patterns to differentiate benign from malignant tissues. Ranges of measurement values for benign and malignant samples overlap (Figure 2), so no simple cut-off can be applied. Medical experts describe nuclei as ‘large’ or ‘irregular’, and we may model such descriptions using fuzzy sets. For the choice of hybrid technique refer to [Section: Hybrid technique].

## 1.6 Scope and limitations

The dataset contains measurements on 569 patients, taken in the early 1990s, at the University of Wisconsin, so our results may not hold for samples taken at other hospitals. This project was developed for educational purposes and is **not for clinical application**.

---

# 2. Dataset

## 2.1 Source and collection

We use the **Breast Cancer Wisconsin (Diagnostic)** dataset (WDBC) from the UCI Machine Learning Repository.

> Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B

Each row corresponds to a patient. For each of the 10 measurements of the cell nuclei in an FNA image (Table 1), 3 statistics were computed over all nuclei in the image: the **mean**, the **Standard Error (SE)** and the **"worst"** value, i.e. the mean of the three largest values. This gives 30 features per patient.

**Table 1: The 10 measurements of each cell nucleus**

| Measurement | Meaning |
|---|---|
| radius | mean distance from the center to points on the outline |
| texture | standard deviation of the gray-scale values |
| perimeter | length of the outline |
| area | area of the nucleus |
| smoothness | local variation in radius lengths |
| compactness | perimeter² / area − 1.0 |
| concavity | severity of the concave (inward-curving) parts of the outline |
| concave points | number of concave parts of the outline |
| symmetry | symmetry of the nucleus |
| fractal dimension | "coastline approximation" − 1; irregularity of the outline |

**Table 2: The dataset at a glance**

| Property | Value |
|---|---|
| Source | UCI Machine Learning Repository, id 17 (DOI 10.24432/C5DW2B) |
| License | CC BY 4.0 |
| Patients | 569 |
| Input features | 30 real-valued (10 measurements × mean, SE, worst) |
| Target | diagnosis: malignant (1) or benign (0) |
| Class balance | 357 benign (62.7%), 212 malignant (37.3%) |
| Missing, duplicate or invalid values | none |

*Figure 1: Class balance of the WDBC dataset (`results/eda/class_balance.png`).*

## 2.2 Data preparation

1. **Collect:** We downloaded files `wdbc.data` and `wdbc.names` from UCI.
2. **Clean:** We wrote `wdbc_clean.csv`: we dropped the ‘ID’ column, changed the labels such that ‘malignant’ is represented by 1 and ‘benign’ by 0, and added a header row. The clean file has 31 columns: the 30 features, named like ‘mean radius’, ‘radius SE’ and ‘worst radius’, followed by ‘diagnosis’. No patient rows were removed and no measurement values were changed.
3. **Split:** The patients were randomly partitioned into 80% (455) for training and 20% (114) for testing, repeated five times. Hyperparameters (the size of the hidden layer and the number of training epochs) were selected using a validation set (20% of the training data); the test data was never used to choose them.
4. **Scale:** Each feature is mean centered and normalized by the standard deviation, calculated on the training data only.

## 2.3 Exploratory analysis

**Features in the dataset have extremely varying scales**: ‘worst area’ can be as high as 4254, while ‘fractal dimension SE’ never goes above 0.0298. The high scale features saturate the sigmoid activation function and learning stops: without scaling, the model reached only **61.4%** accuracy on the test set, compared with **95.6%** on the same split with scaling.

**Certain features help differentiate the classes well; other features do not** (Figure 2). For example, ‘worst concave points’ averages 0.0744 for benign and 0.1822 for malignant patients, while ‘texture SE’ is 1.2204 and 1.2109. The developers of the dataset indicate that if all 30 features are utilized, it is possible to define a linear classifier that successfully separates the classes.

*Figure 2: Plot of features for benign and malignant patients (`results/eda/feature_histograms.png`).*

**13 patients have value 0** for each of the six concavity and concave-points features, all of them benign. These are not missing values; a value of 0 means the margins of the nucleus are regular, so we retained them.

## 2.4 Why we chose this dataset

We evaluated candidate datasets using a simple neural network: two layers of sigmoid neurons, mean squared error, per example gradient descent, learning rate 0.1, 200 epochs and five random 80/20 splits.

**Table 3: Dataset selection results**

| Dataset | Accuracy | Decision |
|---|---|---|
| **WDBC, all 30 features** | **98.1% ± 1.5** (malignant recall 0.97) | **Chosen** |
| WDBC, top 3 features | 93.2% ± 1.5 | still useful with few inputs |
| WDBC, always guessing the most common class | 60.9% | reference point |
| Heart Disease (Cleveland) | 70% ± 6.7 | rejected: noisy |
| Indian Liver Patient (ILPD) | below the most-common-class guess | rejected |
| Pima Indians Diabetes | — | rejected: withdrawn from UCI |

The top 3 features are mean concave points, worst concave points and worst perimeter. The final baseline experiment (see Experiments) used settings optimized using the validation data, so its values may differ slightly.

WDBC was chosen because:

- it is a real medical problem with clear practical value;
- it doesn’t contain missing values or duplicate entries, and it’s open access;
- our neural network classifies it consistently above the majority class baseline;
- our baseline uses all 30 features, but the dataset remains informative with only 3, which leaves room for a hybrid system to add value, for example by using fewer inputs or explainable rules;
- it fits the soft computing techniques we studied: benign/malignant medical diagnosis is a typical classification task for neural networks and a typical example of fuzzy rule-based reasoning.
