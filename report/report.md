# 1. Application

## 1.1 Problem

We attempt to classify breast masses as either **benign** (non-cancerous) or **malignant** (cancerous), using parameters measured from images of tissues. This is a **binary classification** problem.

## 1.2 Why it matters

Breast cancer is very common among women, and early detection of cancer increases a patient’s survival rate. Usually, the first test done is the **Fine Needle Aspirate (FNA)**, where a cytopathologist examines the cells on a slide, which makes evaluation heavily dependent on the cytopathologist’s level of training and experience. Measuring cell features from a digital image of the FNA sample is possible, as demonstrated by the creators of our dataset (Wolberg, Street and Mangasarian, 1994).

## 1.3 What the system does

The system takes **30 numeric measurements** of the cell nuclei in one FNA image. The neural network produces a malignancy score between 0 and 1. The fuzzy stage combines this score with three of the original measurements and returns a risk score between 0 and 100, with a risk of at least 50 classified as malignant. It is intended for educational decision-support experiments.

## 1.4 Success criteria

The most severe error is a **false negative**, i.e., labeling a malignant mass as benign, as this will result in a delay in medical treatment. We therefore report:

- overall **accuracy**;
- **recall on the malignant class**, i.e. the percentage of correctly identified malignant tumors;
- the **confusion matrix**.

The system will need to do better than the “majority baseline” model which always answers “benign” (60.9% on our test sets). The hybrid model is evaluated in the same way, and on the same data partitions, as the plain neural network of Part 1 (see Section 5).

## 1.5 Why this problem suits soft computing

Neural networks learn by example, and here we cannot define precise rule based patterns to differentiate benign from malignant tissues. Ranges of measurement values for benign and malignant samples overlap (Figure 2), so no simple cut-off can be applied. Medical experts describe nuclei as ‘large’ or ‘irregular’, and we may model such descriptions using fuzzy sets. For the choice of hybrid technique refer to Section 3.

## 1.6 Scope and limitations

The dataset contains measurements on 569 patients, taken in the early 1990s, at the University of Wisconsin, so our results may not hold for samples taken at other hospitals. This project was developed for educational purposes and is **not for clinical application**.

---

# 2. Dataset

## 2.1 Source and collection

We use the **Breast Cancer Wisconsin (Diagnostic)** dataset (WDBC) from the UCI Machine Learning Repository.

> Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
>
> Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1994). Machine learning techniques to diagnose breast cancer from fine-needle aspirates. *Cancer Letters*, 77, 163–171.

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
3. **Split:** The patients were randomly partitioned into 80% (455) for training and 20% (114) for testing, repeated five times. For each split, 20% of the training data was held out for validation. The epoch count was selected from the mean validation loss across the five splits, and the hidden-layer size was investigated using the same procedure. Each training run excludes its own test partition.
4. **Scale:** Each feature is mean centered and normalized by the standard deviation, calculated on the training data only.

## 2.3 Exploratory analysis

**Features in the dataset have extremely varying scales**: ‘worst area’ can be as high as 4254, while ‘fractal dimension SE’ never goes above 0.0298. The high scale features saturate the sigmoid activation function and learning stops: without scaling, the model reached only **61.4%** accuracy on the test set (it predicted benign for every patient, so this equals the majority baseline of that split), compared with **95.6%** on the same split with scaling.

**Certain features help differentiate the classes well; other features do not** (Figure 2). For example, ‘worst concave points’ averages 0.0744 for benign and 0.1822 for malignant patients, while ‘texture SE’ is 1.2204 and 1.2109. The developers of the dataset indicate that if all 30 features are utilized, it is possible to define a linear classifier that successfully separates the classes.

*Figure 2: Plot of features for benign and malignant patients (`results/eda/feature_histograms.png`).*

**13 patients have value 0** for each of the six concavity and concave-points features, all of them benign. These are not missing values; a value of 0 means the margins of the nucleus are regular, so we retained them.

## 2.4 Why we chose this dataset

We evaluated candidate datasets using a simple neural network: two layers of sigmoid neurons, mean squared error, per example gradient descent, learning rate 0.3, 200 epochs and five random 80/20 splits.

**Table 3: Dataset selection results**

| Dataset | Accuracy | Decision |
|---|---|---|
| **WDBC, all 30 features** | **97.9% ± 1.4** (malignant recall 0.97) | **Chosen** |
| WDBC, top 3 features | 93.0% ± 2.3 | still useful with few inputs |
| WDBC, always guessing the most common class | 60.9% | reference point |
| Heart Disease (Cleveland) | 70% ± 6.7 | rejected: noisy |
| Indian Liver Patient (ILPD) | below the most-common-class guess | rejected |
| Pima Indians Diabetes | — | rejected: withdrawn from UCI |

*Note: the Heart Disease and ILPD rows come from an earlier run with learning rate 0.1 and an earlier version of the loss function (without the ½ factor), so they are not directly comparable with the WDBC rows, which use the final settings above.*

The top 3 features are mean concave points, worst concave points and worst perimeter.

WDBC was chosen because:

- it is a real medical problem with clear practical value;
- it doesn’t contain missing values or duplicate entries, and it’s open access;
- our neural network classifies it consistently above the majority class baseline;
- our baseline uses all 30 features, but the dataset remains informative with only 3, which leaves room for a hybrid system to add value, for example by using fewer inputs or explainable rules;
- it fits the soft computing techniques we studied: benign/malignant medical diagnosis is a typical classification task for neural networks and a typical example of fuzzy rule-based reasoning.


---

# 3. The hybrid technique

## 3.1 What we chose

We built a **neuro-fuzzy system with a sequential integration strategy**. The neural network we implemented from scratch (Part 1) reads all 30 measurements of a patient and produces a malignancy score between 0 and 1. That score is not the final answer: it is passed as an input to a fuzzy inference system, which combines it with three directly measurable tumour features and produces a final **risk value from 0 to 100**. A risk of 50 or more is reported as malignant.

This matches the brief's definition of a sequential hybrid: one technique processes the data and passes its output to the other as part of a pipeline.

The neural network is implemented from scratch. The fuzzy stage uses Scikit-Fuzzy 0.5.0, which is permitted for the neuro-fuzzy option in the assignment. Its Mamdani inference follows the fuzzification, inference, aggregation, and centroid defuzzification steps from Lab 4.

## 3.2 Why a neural network

- The decision depends on 30 numeric measurements that interact in ways that are hard to write as hand-made rules. A network learns this mapping from labelled examples.
- It works: on five different train/test splits the network reaches 97.4% mean accuracy, against 60.9% for always predicting the majority class (benign).
- It is fast. Training takes about 0.1 seconds per split, so the system can be re-trained and tested many times.

## 3.3 Why fuzzy logic

- **The problem is graded, not crisp.** Medical measurements such as "concave points" or "perimeter" do not have a sharp boundary between "normal" and "abnormal". A tumour with a mean concave-points value halfway between the benign and malignant averages is partly "medium" and partly "high". Fuzzy sets express exactly this.
- **A neural network is a black box.** It returns one number, and nobody can say why. A fuzzy rule base is readable: each rule is an "IF … THEN …" sentence that a clinician can check, and the system can list which rules fired for a given patient.
- **The fuzzy layer adds a second opinion.** It looks at three raw features (mean concave points, worst concave points, worst perimeter) that separate the two classes. In Section 2.3, for example, worst concave points averages 0.0744 for benign and 0.1822 for malignant patients. If the network and these features disagree, the rules lower the confidence and push the risk towards the middle. We picked these three because they separate benign from malignant patients better than any other feature: the gap between the benign and malignant averages is 1.64 (worst concave points), 1.62 (worst perimeter) and 1.61 (mean concave points) standard deviations.

## 3.4 Comparison of the techniques

| Option | Problem |
|---|---|
| Neural network only | Accurate, but gives no explanation and no way to express "the evidence disagrees". |
| Fuzzy logic only | We would have to design memberships and rules by hand for all 30 features, and nothing would be learned from the data. |
| Neuro-fuzzy (ours) | The network does the learning; the fuzzy layer makes the final decision readable and flags disagreement. |

## 3.5 Why sequential integration

The network is the main predictor, and the fuzzy system post-processes its output. One stage feeds the next in a straight pipeline, so each stage can be tested separately (the network alone is our baseline) and the hybrid can be compared fairly against it.

## 3.6 Expected contribution of the hybrid

The first three rules map the network score straight to a risk level (low → low, medium → medium, high → high). Because of this, the fuzzy layer is not expected to change many decisions; it is expected to make them **explainable** and to **move uncertain cases towards the middle** so they can be flagged for review. We therefore evaluate it on both accuracy and the review-band measure in Section 5, and we report honestly where it does and does not help.

---

# 4. System architecture

## 4.1 Overview

```
 patient: 30 measurements
        |
        v
 +----------------------+
 | Standard scaler      |   fitted on training data only
 +----------------------+
        |
        v
 +----------------------+
 | Neural network       |   30 -> 8 (sigmoid) -> 1 (sigmoid)
 | (from scratch)       |   trained with backpropagation
 +----------------------+
        |  malignancy score  s in [0, 1]
        v
 +-----------------------------------------------------------+
 | Fuzzy inference system (Mamdani style)                    |
 |                                                           |
 |  inputs: s, mean concave points, worst concave points,    |
 |          worst perimeter (raw, unscaled values)           |
 |                                                           |
 |  1. Fuzzification   -> membership in low / medium / high  |
 |  2. Rule evaluation -> 9 IF-THEN rules (AND=min, OR=max,  |
 |                        NOT=1-x)                           |
 |  3. Aggregation     -> strength per risk level (max)      |
 |  4. Defuzzification -> centroid -> risk 0..100            |
 +-----------------------------------------------------------+
        |  risk r
        v
 r >= 50 -> MALIGNANT        r < 50 -> BENIGN
 (plus the list of rules that fired = explanation)
```

![System architecture](../results/screenshots/hybrid_architecture.png)

## 4.2 Stage by stage

**Preprocessing.** The 30 features are standardised (zero mean, unit variance). The scaler is fitted on the training data only, so no information from the test set leaks into training. The fuzzy stage receives the original, unscaled values of its three features so that the fuzzy sets stay in real medical units.

**Neural network (Part 1).** A fully connected feed-forward network with one hidden layer of 8 sigmoid neurons and one sigmoid output neuron. It is trained with stochastic backpropagation (one update per example), mean squared error, and a learning rate of 0.3 for 10 epochs. Epochs and hidden size were chosen on validation data taken from the training set (Section 5.2). The trained model and scaler can be saved to JSON files and loaded again; the reloaded model gives identical predictions.

**Fuzzification.** Every input has three fuzzy sets, *low*, *medium* and *high*:

- *Network score:* fixed sets over 0 to 1. Low is a trapezoid (0, 0, 0.25, 0.5), medium is a triangle (0.25, 0.5, 0.75), and high is a trapezoid (0.5, 0.75, 1, 1).
- *Each tumour feature:* the sets are built from the training data. Let `a` be the median value among benign training patients, `c` the median among malignant ones, and `mid = (a + c) / 2`. Then low = trapezoid (0, 0, a, mid), medium = triangle (a, mid, c), and high = trapezoid (mid, c, hi, hi), where `hi` is twice the largest training value. The sets therefore follow the real data, and the test set is never used to build them.
- *Output (risk):* five triangles over 0 to 100: very low (0, 0, 25), low (0, 25, 50), medium (25, 50, 75), high (50, 75, 100), very high (75, 100, 100).

**Rule base.** Let *nn* be the network score and *mc*, *wc*, *wp* the three features. "Strong evidence" means all three features are high; "high evidence" means at least one is high; "low evidence" means all three are low.

| # | Rule | Purpose |
|---|---|---|
| 1 | IF nn is low THEN risk is low | follow the network |
| 2 | IF nn is medium THEN risk is medium | follow the network |
| 3 | IF nn is high THEN risk is high | follow the network |
| 4 | IF nn is low AND low evidence THEN risk is very low | network and features agree: benign |
| 5 | IF nn is high AND strong evidence THEN risk is very high | network and features agree: malignant |
| 6 | IF nn is medium AND strong evidence THEN risk is high | features resolve an uncertain score upward |
| 7 | IF nn is medium AND low evidence THEN risk is low | features resolve an uncertain score downward |
| 8 | IF nn is low AND strong evidence THEN risk is medium | disagreement: do not stay confident |
| 9 | IF nn is high AND NOT (high evidence) THEN risk is medium | disagreement: do not stay confident |

**Rule evaluation and aggregation.** AND uses the minimum, OR the maximum, and NOT is 1 − x, as in Lab 4. The strength of a rule is the strength of its antecedent. When several rules give the same risk level, the strongest one is kept. Scikit-Fuzzy clips each output membership function at its corresponding strength and combines the clipped functions using the maximum at each risk value.

**Defuzzification.** We use the centroid method from Lab 4. If `strength_i` is the aggregated strength of risk set `i` and `μ_i(z)` is its membership function at risk value `z`, the aggregated output is

`μ_agg(z) = max_i(min(strength_i, μ_i(z)))`

The crisp risk is the centre of gravity of that aggregated shape over the range 0 to 100.

`risk = ∫ z × μ_agg(z) dz / ∫ μ_agg(z) dz`

Scikit-Fuzzy calculates this value with `defuzzify_method="centroid"`. The final label is malignant when the risk is at least 50.

## 4.3 Worked example

The program `demo.py` prints every stage for one patient. For test patient 1 of split 1 (a benign case):

- Network score 0.0071, so *nn* is low with membership 1.00.
- Worst perimeter is 103.7, which is low with membership 0.30 and medium with membership 0.70. The other two features are low with membership 1.00.
- Rule 1 fires with strength 1.00. Rule 4 fires with strength min(1.00, min(1.00, 0.30, 1.00)) = 0.30.
- Output strengths: very low 0.30, low 1.00.
- The very-low risk triangle is clipped at approximately 0.30 and the low risk triangle at 1.00. The maximum of these clipped shapes forms the aggregated output. Its centroid is **24.1**, which is below 50, so the decision is **benign**. The true diagnosis is benign.

## 4.4 Code structure

| Folder / file | Content |
|---|---|
| `nn/` | Part 1: layers, activations, loss, optimiser, network, metrics, scaler, save/load |
| `data_processing/` | Loading the dataset, writing the clean CSV, exploratory charts |
| `hybrid/wdbc_fuzzy.py` | Scikit-Fuzzy membership functions, the nine rules, Mamdani inference, centroid defuzzification and explanations |
| `hybrid/hybrid_model.py` | `HybridModel`: runs the network, then the fuzzy system, and builds the explanation |
| `experiments/baseline_wdbc.py` | Neural network validation, training, testing and save/load verification |
| `experiments/hybrid_wdbc.py` | Baseline and hybrid comparison over five splits |
| `experiments/explain_patients.py` | Step-by-step explanations for five selected test patient scenarios |
| `demo.py` | Prints the full explanation for a chosen patient |
| `tests/` | 55 automated tests |

---

# 5. Experiments and results

## 5.1 Setup

- **Data:** the Breast Cancer Wisconsin (Diagnostic) data, 569 patients, 30 features (Section 2).
- **Splits:** five different random splits (seeds 1 to 5), each with 455 training and 114 test patients. All results are the mean and standard deviation over these five test sets. Using five splits protects us from drawing conclusions from one lucky or unlucky split.
- **Metrics:** accuracy, **malignant recall** (the share of cancers found, because a missed cancer is the costly mistake), the confusion matrix, and the majority-class baseline (always predict benign).
- **Choosing settings:** each validation run uses a partition of its own training data. The epoch count is selected from the average validation loss, with eight hidden units retained after comparing hidden-layer sizes. The repeated partitions overlap across seeds, so the shared hyperparameter selection is not fully independent of every test partition.
- **Review bands**, fixed before looking at any test result: a patient is "suspicious" if the network score is in [0.4, 0.6) or the hybrid risk is in [40, 60).

## 5.2 Choosing the network settings (validation data)

Number of epochs (8 hidden neurons):

| Epochs | Validation loss | Accuracy | Malignant recall |
|---|---|---|---|
| 5 | 0.0115 ± 0.0046 | 0.9780 | 0.9584 |
| **10** | **0.0102 ± 0.0052** | 0.9824 | 0.9641 |
| 25 | 0.0108 ± 0.0058 | 0.9736 | 0.9415 |
| 50 | 0.0123 ± 0.0061 | 0.9670 | 0.9364 |
| 100 | 0.0158 ± 0.0092 | 0.9582 | 0.9312 |
| 200 | 0.0179 ± 0.0109 | 0.9560 | 0.9312 |

The loss is lowest at 10 epochs and then rises: training for longer starts to over-fit the training data, so we use **10 epochs**.

Hidden-layer size (10 epochs):

| Hidden neurons | Validation loss | Accuracy | Malignant recall |
|---|---|---|---|
| 2 | 0.0103 ± 0.0052 | 0.9780 | 0.9525 |
| 4 | 0.0103 ± 0.0052 | 0.9824 | 0.9590 |
| 8 | 0.0102 ± 0.0052 | 0.9824 | 0.9641 |
| 16 | 0.0100 ± 0.0053 | 0.9802 | 0.9590 |
| 32 | 0.0101 ± 0.0055 | 0.9780 | 0.9590 |

All sizes perform almost the same (the differences are far smaller than the standard deviation), so the size is not critical. We kept **8 hidden neurons**, which is small and fast.

## 5.3 Baseline: the neural network alone (test data)

| Split seed | Accuracy | Malignant recall | Missed cancers (FN) | False alarms (FP) |
|---|---|---|---|---|
| 1 | 0.9561 | 0.9091 | 4 | 1 |
| 2 | 0.9912 | 1.0000 | 0 | 1 |
| 3 | 1.0000 | 1.0000 | 0 | 0 |
| 4 | 0.9561 | 0.9048 | 4 | 1 |
| 5 | 0.9649 | 0.9318 | 3 | 1 |
| **Mean ± std** | **0.9737 ± 0.0184** | **0.9491 ± 0.0425** | | |

Mean test loss is 0.0096 ± 0.0062, against a majority-class accuracy of 0.6088 ± 0.0153. Over the five test sets there are 15 errors in 570 predictions (11 missed cancers and 4 false alarms). Note that the five test sets overlap, so these are counts over splits, not 570 different patients.

We also checked that saving the model and scaler to JSON and loading them again gives identical predictions (`True`).

## 5.4 Hybrid versus baseline (test data)

| | Accuracy | Malignant recall |
|---|---|---|
| Network alone | 0.9737 ± 0.0184 | 0.9491 ± 0.0425 |
| Hybrid (network + fuzzy) | 0.9737 ± 0.0184 | 0.9491 ± 0.0425 |

On every split the hybrid made exactly the same decisions as the network (**0 decisions changed**).

Review bands (how many patients are flagged as suspicious, and how many of those flagged patients are actually misclassified):

| Split seed | Network band: flagged / errors inside | Hybrid band: flagged / errors inside |
|---|---|---|
| 1 | 2 / 1 | 2 / 1 |
| 2 | 3 / 1 | 3 / 1 |
| 3 | 0 / 0 | 0 / 0 |
| 4 | 1 / 1 | 1 / 1 |
| 5 | 2 / 2 | 2 / 2 |
| **Total** | **8 / 5** | **8 / 5** |

## 5.5 Discussion

1. **Accuracy and recall.** The hybrid reproduces the network's decisions on all five splits. Rules 1 to 3 provide risk levels based on the NN score, and the additional rules adjust the risk according to the three features. These adjustments did not cross the classification threshold in the evaluated test data (Section 3.6).
2. **The hybrid adds explanation.** For every patient the system lists the rules that fired and the membership values behind them (Section 6). The network alone cannot do this.
3. **Review-band coverage.** The bands flag only 8 patients, and 5 of the 15 errors are among them. The other 10 errors are confident mistakes. For example, test patient 0 of split 1 is malignant, but the network score is 0.0672. The three selected features have predominantly medium memberships, with a high membership of 0.19 for worst concave points. Rule 8 requires all three high memberships, so it does not fire and the risk is 25.0 (benign).
4. **Limitation and possible improvement.** Rule 8 raises risk when the NN score is low and all three features are high. Rule 9 reduces risk when the NN score is high and the features provide little high evidence. A rule for low NN scores with predominantly medium features, or tuning the fuzzy sets, could be investigated using validation data and evaluated on an independent test set.
5. **Limits of the study.** One dataset, five splits, and a small test set per split (114 patients), so a difference of one or two patients moves accuracy by about 1%. The system is a course project and not a medical device.

---

# 6. System screenshots

*Figure 3: Baseline network and hybrid on the five test splits (mean accuracy and malignant recall).*

![Test results](../results/screenshots/test_results.png)

*Figure 4: `python demo.py --patient 1`, a benign patient explained step by step (the worked example of Section 4.3).*

![Demo, patient 1](../results/screenshots/system_demo_patient1.png)

*Figure 5: `python demo.py --patient 0`, a malignant patient the system misses (Section 5.5, point 3).*

![Demo, patient 0](../results/screenshots/system_demo.png)

*Figure 6: `python demo.py --list-errors`, the test patients of split 1 that the network gets wrong.*

![Demo, list of errors](../results/screenshots/system_demo_list_errors.png)

---

# Appendix: initial design and use of AI


## A.1 Our initial design (before using AI)

This section describes the design idea we started from. The final implementation, and the choices we made while building it, are explained in Sections 3 to 5.

**Problem.** Our goal was to classify a breast tumour as benign or malignant from numeric measurements of the cell nuclei in a digital image of a fine needle aspirate. We treated this as a binary classification problem in which missing a malignant tumour is the most serious error.

**Neural network.** We planned to implement a feed-forward neural network from scratch in Python using NumPy, without any ready-made neural network library. The network would have an input layer with one input per dataset feature, a hidden layer, and an output layer that produces a single score between 0 and 1, interpreted as the network's estimate that the tumour is malignant. It would be trained with forward propagation and backpropagation, and it would support evaluation, prediction, and saving and loading the trained model.

**Fuzzy logic.** We planned to use fuzzy logic to describe values in linguistic terms, in the way a specialist might describe a measurement as "low", "medium" or "high". Both the network's score and a small number of selected medical features would be represented by fuzzy sets with membership functions, and IF–THEN rules would combine them into a risk level.

**Hybrid integration.** We chose a sequential design. First, the neural network processes the patient's measurements and produces its score. Then the fuzzy system takes that score together with the selected features, applies its rules, and produces a risk value and a final decision. Because each rule is a readable sentence, the rules that fire for a patient also explain the decision.

```
patient measurements --> neural network --> score --+
selected features ----------------------------------+--> fuzzy rules --> risk + explanation --> benign / malignant
```

**Expected benefits.** We expected the neural network to provide the predictive ability, because it can learn from labelled examples patterns that are hard to write as rules. We expected the fuzzy system to provide interpretability, because its rules and membership degrees show why a decision was made. Our aim was a system whose decisions are easier to understand and check than those of a neural network alone.

## A.2 Where and how we used AI
Tool: Claude
prompt: I want to make sure the project is working correctly and that everything matches the assignment requirements. Use the code that's already in the repo and don't change anything.

Run the project and try the different parts, including the baseline and hybrid models, and check if the results make sense.

I also want to check the fuzzy system with different inputs, not just normal cases, and see if it handles them correctly. Try the demo as well and check if saving and loading the model affects the predictions in any way.

For the experiments, check that we're not using test data when choosing the model settings, and compare the baseline and hybrid results across the 5 splits.

Finally, check the results against what's written in the report and see if there are any differences or things that don't seem right.

Please run the tests too and give me the actual results, including any errors or unexpected behavior. Don't modify the code or adjust the results just to make them match the report.

### Prompts used during implementation

**Person 1**

> For this, you will write the neural network using NumPy.
>
> You should put different parts of your neural network in different classes (layers, activation functions, loss functions and optimizers). This will help you easily add more parts to the network later.
>
> For layers you should create a Dense layer class that inherits from a Layer class.
>
> Y = X @ W + b
>
> Layer weights should be initialized with small random values and biases with 0. Each layer should have a forward and backward pass.
>
> Write activation functions for ReLU, Sigmoid, Tanh and Linear and their derivatives. Make sure the Sigmoid function is numerically stable.
>
> For the loss functions, implement MSE using:
>
> Loss = 0.5 \* mean((y_pred - y_true)²)
>
> For backpropagation, use its derivative with respect to the predictions.
>
> The NeuralNetwork class should allow the user to change both layers and some of its hyper parameters. It should support forward and backward passes of gradient descent with a mini batch or a randomly selected training set. Continue training until the validation loss no longer decreases. Predictions should be classified as 1 if the network predicts values greater than 0.5, and 0 otherwise.
>
> Write a method to assess network predictions using metric functions.
>
> Implement saving and loading of the model using JSON format to represent the model’s weights, biases, loss, optimizer and other parameters. Create a separate class to register each of the components of the model.
>
> Keep the code simple and clean, first calculate gradients, then update weights. Complete the back propagation step starting with the output layer.

**Person 2**

> Implement optimizer, scaler, train_test_split and classification metrics.
>
> Follow existing code structure and use NumPy where appropriate.
>
> Create an Optimizer base class. It should have a step method with parameters for network layers and a learning rate. After creating the base class implement SGD:
>
> w = w - learning_rate \* gradient
>
> b = b - learning_rate \* db
>
> Create methods to_dict and from_dict to serialize, and an optimizer registry class to deserialize.
>
> Create a Scaler base class and a StandardScaler class. First find the mean and standard deviation of each feature across samples (axis=0). Then write the feature scaling step as:
>
> x_scaled = (x - mean) / std
>
> Replace features with 0 standard deviation with standard deviation of 1.
>
> Create a train_test_split method to randomly shuffle the indices of samples and split X and y using those indices according to the test set size. Use default_rng of NumPy to set the random seed.
>
> Within classification_metrics, first write a to_labels method to turn sigmoid predictions into classes using a threshold of 0.5. After that create methods to calculate overall accuracy, a confusion matrix and recall for binary classes. Put the true classes in rows for the confusion matrix. If the true positive class doesn’t have any examples in the sample, let recall be 0.

**Person 3**

> I am building a neural network to classify the WDBC dataset (wdbc.data) using only NumPy.
>
> I need the following:
>
> 1\. **Data:** Load data with csv. Delete first column. Change M to 1 and B to 0. Confirm data shape is (569,30), (569,1). Verify the positive and negative class counts are 212 and 357. Use 80% of the data to create a training set and 20% to create a test set. Use 20% of the training set to create a validation set. Standardize both the training, validation and test sets using the mean and standard deviation of only the training set.
>
> 2\. **Network architecture:** 30 input units, 8 hidden units with sigmoid activation, 1 output unit with sigmoid activation. Set biases to 0, weights to small random numbers.
>
> 3\. **Training:** For forward and backpropagation do so sample by sample.
>
> E = 1/2(y-a)²
>
> δoutput = (a-y)a(1-a)
>
> δhidden = (Σ δoutput × w) × a(1-a)
>
> w = w - 0.3 × δ × input
>
> Calculate the average loss in each epoch and print it out. For backpropagation, calculate the delta values of the hidden units before updating weights of the output unit.
>
> 4\. **Experiments:** Train the neural net for 5, 10, 25, 50, 100, and 200 epochs. Find the best model configuration based on loss on the validation set. On the test set, evaluate the loss, the accuracy and recall of predictions for the malignant class. Construct a confusion matrix. Repeat this process 5 times, creating different data partitions each time. Create a confusion matrix on test data. Compare results to predicting the most frequent class for all examples.
>
> 5\. **Saving and predictions:** Save the model as JSON and use threshold 0.5 to make classification predictions for new cases.
>
> 6\. **Hand calculation:** Before training the network perform a hand calculation. Set up a network with 2 inputs, 2 hidden neurons with sigmoid activation, 1 output neuron with sigmoid activation. Input x=[0,1], y=0, bias=1. For hidden layer neurons weights are [0.3, -0.9, 1] and [-1.2, 1, 1]. For output layer neuron weights are [1, 0.8] and bias 0. Learning rate is 0.3. Output what you calculated. It should be around 0.759 with delta 0.139. Output layer weights after update should be around 0.967 and 0.78.
>
> Keep the code simple, object-oriented and explain the important parts clearly.

**Person 4**

> Please write code to create a fuzzy logic system and a HybridModel with a fuzzy logic system and a neural network inside it.
>
> The fuzzy system should use the library scikit-fuzzy. It should have inputs mean concave points (mc), worst concave points (wc), worst perimeter (wp) and neural network (nn).
>
> Define the membership functions for the NN score using these sets:
>
> - low: (0, 0, 0.25, 0.5)
> - medium: (0.25, 0.5, 0.75)
> - high: (0.5, 0.75, 1, 1)
>
> Define 5 membership sets for the output risk from 0 to 100:
>
> - very low: (0, 0, 25)
> - low: (0, 25, 50)
> - medium: (25, 50, 75)
> - high: (50, 75, 100)
> - very high: (75, 100, 100)
>
> Using the training data find the median value for benign and malignant examples for each of the three medical features to create low, medium and high membership sets. Let the maximum value of the feature space be 2 times the maximum value found in the training data for that feature.
>
> Write the following fuzzy rules based on neural network output:
>
> - NN low → risk low
> - NN medium → risk medium
> - NN high → risk high
> - NN low AND all three features low → very low risk
> - NN high AND all three features high → very high risk
> - NN medium AND all three features high → high risk
> - NN medium AND all three features low → low risk
> - NN low AND all three features high → a configurable conflict output (default medium)
> - NN high AND none of the features is high → medium risk
>
> Use ‘OR’ operation to evaluate the ‘high’ rules, and use ‘AND’ to evaluate rules with all features being ‘high’ or all features being ‘low’.
>
> The output should use centroid defuzzification.
>
> In HybridModel first run the neural network. Use its output and other features as inputs to the fuzzy system. Map the output risk value of the fuzzy logic part to a scale of 0 to 100 and based on whether it is greater than 50 or not output prediction of the model.
>
> Implement explain method to return predictions of neural network, fuzzy membership of features, fired rules, risk of predictions and class prediction label.
>
> Do not use column indexes in the code, use the name of the column instead. Keep the code simple and consistent with other classes in this project.

**Person 5**

> Implement a demo file for my Neuro-Fuzzy project using the existing components.
>
> The demo should:
> - Load, split, and standardize the WDBC dataset.
> - Experiment with different epochs and hidden-layer sizes.
> - Train and evaluate the Neural Network across five random seeds.
> - Integrate the trained Neural Network with the Fuzzy System.
> - Compare both models using accuracy, recall, and confusion matrices.
> - Display sample predictions and fuzzy rule explanations.
> - Print and save the experimental results in JSON.
>
> Keep the code simple and modular. Reuse existing components, prevent data leakage, and explain each function.

### Planning, data and testing prompts

The following prompts document the AI-assisted work carried out during the project. We did not copy any answer directly: we checked every suggestion against our own code, data and results.

**Prompt 1: Project planning**

```
We are a team of four building a hybrid soft computing system for a university project. The problem is to classify breast tumours as benign or malignant from 30 numeric cell measurements (Breast Cancer Wisconsin Diagnostic dataset, 569 patients).

Requirements:
1. A feed-forward neural network written from scratch in Python with numpy only. It must support defining the architecture, setting hyperparameters, training with forward propagation and backpropagation, evaluating, predicting, and saving the trained model to a file and loading it again.
2. A hybrid system that combines this network with fuzzy logic (a fuzzy logic library is allowed for the fuzzy part only), integrated sequentially: the network's output is passed to a fuzzy rule base that produces the final decision.
3. An evaluation that compares the network alone with the hybrid system.
4. A report.

Give us:
- a step-by-step plan in this order: understand the problem; collect, analyse and prepare the data; design the network; train it; test it; design the fuzzy system (fuzzification, rule evaluation, aggregation, defuzzification); integrate the two; evaluate; write the report;
- a split of the work into 4 roles, each with clear deliverables;
- the main risks (for example, using test data to choose settings) and how to avoid them;
- a folder structure for the code.

Do not write any code.
```

**Prompt 2: Choosing and preparing the dataset**

```
Compare these candidate datasets for a binary medical classification project that uses a neural network written from scratch: Breast Cancer Wisconsin (Diagnostic) (UCI id 17), Heart Disease (Cleveland), Indian Liver Patient (ILPD) and Pima Indians Diabetes. For each one give the number of rows and features, the feature types, missing values, class balance, licence and availability, and how much preprocessing it needs.

Then, for the Breast Cancer Wisconsin file wdbc.data (comma-separated, no header; column 1 = ID, column 2 = diagnosis M or B, columns 3 to 32 = 30 features: 10 measurements, each as mean, standard error and worst value), list the exact preparation steps:
1. read the file;
2. drop the ID column and map M to 1 and B to 0;
3. check the shape (569, 30), the class counts (212 malignant, 357 benign), missing values and duplicate rows;
4. save a clean CSV file with a header row;
5. split the patients into 80% training and 20% test with a fixed random seed, and take 20% of the training part as a validation set;
6. standardise each feature using the mean and standard deviation of the training part only.

Explain why each step is needed and what goes wrong if it is skipped.
```

**Prompt 3: Exploring the data**

```
I have the cleaned Breast Cancer Wisconsin data as x (569 rows, 30 features) and y (569 labels, malignant = 1, benign = 0). Using Python with numpy and matplotlib, tell me which checks and charts to make before training a neural network, and what each one tells me:
(a) a bar chart of the number of benign and malignant patients;
(b) a 6 x 5 grid of histograms, one per feature, with benign and malignant patients overlaid;
(c) the minimum and maximum of every feature, to see whether their scales differ;
(d) the mean of each feature for each class, to find the features that separate the classes best;
(e) rows where the concavity features are 0, and whether these are missing values or real measurements.
For each result, explain what it means for scaling the inputs of the network and for choosing the inputs of a fuzzy rule base.
```

**Prompt 4: Implementing the neural network**

```
Implement a feed-forward neural network from scratch in Python using only numpy, with small classes (layer, activation, loss, optimiser, network), following these steps:

1. Design: input layer of 30 features, one hidden layer of 8 sigmoid neurons, one sigmoid output neuron. Treat the bias as a weight from an extra input x0 = 1. Initialise the weights randomly with small values.
2. Forward propagation: each neuron computes net = sum of (weight * input) + bias, and outputs a = sigmoid(net) = 1 / (1 + e^(-net)).
3. Error: E = 1/2 * sum of (target - output)^2.
4. Backpropagation:
   - output neuron delta: delta_k = (a_k - y_k) * a_k * (1 - a_k);
   - hidden neuron delta: delta_j = (sum over k of delta_k * w_kj) * a_j * (1 - a_j);
   - weight update: w = w - learning_rate * delta * (input to that weight), with learning rate 0.3.
5. Training: loop over the epochs, or stop early when the average error reaches an acceptable value. Update after every single example (stochastic backpropagation), with an option to update after a batch of examples instead. Print the average loss after each epoch.
6. Evaluation and prediction: compute the average loss and the accuracy on a data set; predict the class of new examples (class 1 if the output is at least 0.5).
7. Saving and loading: save the architecture, hyperparameters, weights and biases to a JSON file and load them back.

Before the full code, check the backpropagation by hand on this example and show every intermediate value: 2 inputs, 2 hidden sigmoid neurons, 1 sigmoid output; x1 = 0, x2 = 1, target y = 0, x0 = 1; hidden weights (bias, x1, x2) are [0.3, -0.9, 1] for neuron 1 and [-1.2, 1, 1] for neuron 2; output weights [1, 0.8], no output bias; learning rate 0.3. The output should be about 0.759, the output delta about 0.139, and the updated output weights about 0.967 and 0.78.
```

**Prompt 5: Designing the experiments**

```
Design the experiment that compares (A) our neural network alone with (B) our hybrid system (network score -> fuzzy rules -> risk from 0 to 100, malignant if the risk is at least 50) on the Breast Cancer Wisconsin data.

Requirements:
- 5 random 80/20 train/test splits, with seeds 1 to 5;
- in each split, choose the number of epochs from {5, 10, 25, 50, 100, 200} and the hidden-layer size from {2, 4, 8, 16, 32} using only a validation set taken from the training part;
- fit the scaler and build the fuzzy sets from the training data only;
- use the test set only once, at the end.

Report for every split, and as mean ± standard deviation: accuracy, recall on the malignant class, the confusion matrix, the number of decisions the hybrid changes, and the accuracy of always predicting the most common class. Also define a "review band", fixed before looking at any test result (network score in [0.4, 0.6) or hybrid risk in [40, 60)), and count how many errors fall inside it.

List every place where test data could leak into our choices, and explain how to present the results honestly if the hybrid does not improve the accuracy.
```

**Prompt 6: Testing the system**

```
List the pytest unit tests we need for a neural network written from scratch with numpy and a fuzzy rule system. For each test give the input and the expected output, then the code. Cover:
1. the data loader: shape (569, 30), class counts 212 and 357, and rejecting a row with an unknown label, the wrong number of fields or a non-numeric value; the clean CSV file contains exactly the same values as the raw file;
2. the scaler applies the training mean and standard deviation to new data;
3. the sizes of the train/test split;
4. one backpropagation step reproduces this hand calculation: x1 = 0, x2 = 1, target 0, bias input x0 = 1, hidden weights [0.3, -0.9, 1] and [-1.2, 1, 1], output weights [1, 0.8], sigmoid activations, learning rate 0.3, giving output 0.759, output delta 0.139 and new output weights 0.967 and 0.78;
5. a numerical gradient check of backpropagation;
6. training on XOR reaches 100% accuracy;
7. training stops early when the error reaches an acceptable value;
8. saving and loading the model gives identical predictions;
9. choosing the number of epochs picks the lowest mean validation loss;
10. the fuzzy operators: AND = min, OR = max, NOT = 1 - x; and a washing-machine example with dirt = 60 and fabric = 25 (dirt sets small (0, 0, 20, 40), medium (20, 40, 60, 80), large (60, 80, 100, 100); fabric sets soft, ordinary and stiff with the same points; five triangular wash-time sets on 0 to 60 minutes: (0, 0, 15), (0, 15, 30), (15, 30, 45), (30, 45, 60), (45, 60, 60)), where the centroid output must be 19.34 and the mean of maximum 15.
```

### Auditing and fixing the repository

Tool: Claude Code (in VS Code). We used it to audit the finished project, reproduce every number in the report, and correct outdated documentation. Every change was reviewed before it was committed. Example prompts:

- "pull the last version of the github and audit the whole project then tell me if anything needs to change"
- "make all the fixes required then tell me what you made so i can revise them"
- "is it okay that i used all 30 features of the data set and should i do feature engineering"

What we checked or changed: the defuzzification description now matches the code (centroid), the worked example now uses the real output (risk 24.1), the missing dependencies were added to requirements.txt, the result files were regenerated, and the outdated demo screenshots were retaken.

## A.3 Team contribution

| Member | ID | Parts they implemented and can explain |
|---|---|---|
| | | |
