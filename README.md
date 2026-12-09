# CSPC — Computer Science for Physics and Chemistry
## Lab A Work
My coursework repository. Each practical is under PW<n>/Lab <X>/.
## Setup
Create the environment for a given lab:
```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
---
## PW1 - Lab A: Reproducible Foundations
**What I built:**
- Set up CSPC Git repository with a virtual environment, verified unit tests for radioactive decay simulation using pytest, and benchmarked NumPy speedup against standard Python loops.

**Speed comparison (loop vs NumPy):**
- loop: 0.0114 s
- numpy: 0.0025 s
- speed-up: 4.60x faster
**Tests:** all passing? yes
**Conclusion:**
- Successfully established a reproducible Python environment. Verified that vectorizing array operations with NumPy provides a 4.60x speedup over pure Python loops.  because my computer couldn't download conda with permission of my teacher i replaced it with uv

##PW1 - Lab B:
**What i built:**
A Python script (plot.py) reading decay_observed.csv and creating a $1 \times 2$ subplot comparing raw data to the analytical law $N_0 e^{-\lambda t}$.   A Snakefile pipeline automating the generation of figure.png
**Data vs Analytical Match:
The observed decay data closely follows the theoretical exponential curve ($\lambda = 0.3$) across all time steps.  
 Snakemake Pipeline:
 Tracks file timestamps to run plot.py only when input files change, avoiding redundant runs when outputs are up to date**
** conclusion**
Successfully integrated data visualization with workflow automation, ensuring figures remain reproducible and automatically rebuilt upon data changes.

## PW2 - Lab A:
**What i built:**
Computed velocity and acceleration from noisy 1D position measurements using np.gradient. Reconstructed velocity and position using scipy.integrate.cumulative_trapezoid to observe noise suppression through integration. Created a three-panel plot saved as motion.png showing position, velocity, and acceleration over time.  
**reports on noise and integrating**
Measured Mean Acceleration: -9.81 m/s² (roughly -9.8 m/s², confirming free fall under standard gravity). 
Why Acceleration Was Noisy: Numerical differentiation compares neighboring data points, which magnifies measurement noise in position—differentiating twice amplifies this noise to the point where individual acceleration values swing wildly despite smooth position data.   
What Integrating Back Showed: Integration acts as a sum, causing random noise to cancel out; reconstructing position from noisy acceleration restored the trajectory within about a meter of the original, proving that integration suppresses noise.  
**conclusion**
Differentiation amplifies noise, whereas integration suppresses noise.

##PW2 - Lab B:
What i built:
Compared three optimisation methods (gradient descent, Newton's method, and SLSQP) on convex and complex functions
 Applied optimisation to real chemistry problems by fitting a first-order reaction rate constant from noisy data 
 (kinetics.png), solving for a chemical equilibrium extent using both root-finding and minimisation (equilibrium.png), and 
 locating a titration's equivalence point via numerical differentiation (titration.png). All work completed in PW2/Lab B/ of the CSPC repository.


Part 2 (Three Routes to a Minimum):
 On the easy convex function $f(x)$, all three methods 
(Gradient Descent, Newton's method, and SLSQP) successfully agreed and reached the global minimum at $x \approx 3$. 
On the harder landscape $g(x)$, the choice of starting point ($x_0 = 0.0$ vs $x_0 = 2.0$) heavily changed the outcome, causing the algorithms to land in entirely different local valleys. Newton's method solved for $g'(x) = 0$, but checking the second derivative ($g''(x)$) revealed that it occasionally landed
 on a maximum ($g'' < 0$) or a minimum ($g'' > 0$) depending on the initial guess.
 Part 3 (Fit a Reaction Rate): 
 Minimising the sum of squared errors between the model $C(t) = C_0 e^{-kt}$ and noisy measurements using
  SLSQP yielded a fitted rate constant of $k \approx 0.25$, with the resulting decay curve passing neatly through the experimental data points (saved as kinetics.png)
Part 4 (Chemical Equilibrium): 
Solving the equilibrium imbalance equation via scipy.optimize.newton and scipy.optimize.minimize (SLSQP) gave 
complete agreement ($x \approx 0.66$), yielding equilibrium amounts of $H_2 \approx 0.34\text{ mol}$, $I_2 \approx 0.34\text{ mol}$, and $HI \approx 1.33\text{ mol}$ (saved composition plot as equilibrium.png
Part 5 (Titration Equivalence Point): 
Computing the first derivative of the pH curve with np.gradient and finding the maximum slope via np.argmax successfully 
located the titration's equivalence point at approximately $50\text{ mL}$, where the pH jumps sharply (saved side-by-side plots as titration.png). 



conclusion
On simple landscapes, gradient descent, Newton's method, and SLSQP yield identical results,
 but on complex optimization landscapes, starting points and algorithm behavior dictate the outcome. Numerical optimisation serves as a powerful tool across chemistry for curve-fitting 
 kinetics, solving equilibrium conditions, and finding inflection points.

 ## PW3 - Data, Distributions, Testing, and Causation:
**What i built:**
Loaded and explored the Cleveland Heart Disease dataset (`heart.csv`, UCI Machine Learning Repository / Kaggle `ritwikb3/heart-disease-cleveland`)
 and the synthetic chemical-exposure dataset (`chemicals_cancer.csv`) using `pandas`, `numpy`, `scipy.stats`, and `matplotlib`. Visualised variable distributions and Q-Q plots (`session1_distributions.png`, `session1_qqplots.png`),
  compared maximum heart rate across patient groups with 95% confidence intervals (`session2_thalach_groups.png`), analyzed age-to-heart-rate correlation (`session2_age_vs_thalach.png`), and resolved a confounding variable mystery (`session2_chemicals_confounding.png`). All work completed in `PW3/` of the CSPC repository.

**Session 1 (Distributions & Normality):**
* **Variable Shapes:** `age` shows a unimodal, slightly left-skewed distribution peaking around 55–60 years; `chol` (cholesterol) is strongly right-skewed with high-value outliers (>400 mg/dl); `trestbps` (resting blood pressure) is 
right-skewed with discrete rounding spikes at multiples of 10; and `thalach` (maximum heart rate) is noticeably left-skewed with a tail toward lower heart rates.
* **Normality Verdicts:** Based on Q-Q plots, skewness, and Shapiro-Wilk tests ($\alpha = 0.05$), none of the four variables strictly follows a normal distribution (`chol`, `trestbps`, and `thalach` all yield $p < 10^{-5}$, and `age` shows tail deviations with $p < 0.01$).
 Consequently, non-parametric statistical methods were selected for Session 2.

**Session 2 (Hypothesis Testing, Correlation & Confounding):**
* **Heart Rate Comparison (`thalach` by disease status):** Using a two-sided Mann-Whitney U test (chosen due to the non-normality of `thalach`), healthy patients (`0`) reached a significantly higher mean maximum heart rate ($\approx 158.4 \pm 1.5\text{ bpm}$ SEM, 95% CI: $\pm 3.0\text{ bpm}$) than patients with heart disease
 ($\approx 139.3 \pm 1.9\text{ bpm}$ SEM, 95% CI: $\pm 3.8\text{ bpm}$), with $p < 10^{-13}$. The non-overlapping 95% confidence intervals in `session2_thalach_groups.png` visually confirm this difference.
* **Age vs. Max Heart Rate:** Spearman rank correlation ($\rho \approx -0.39$, $p < 10^{-11}$) and linear regression (`session2_age_vs_thalach.png`) show that `age` and `thalach` move in opposite directions—older patients consistently achieve lower peak heart rates.
* **Chemical-Exposure Mystery (`chemicals_cancer.csv`):** In the naive full-dataset analysis ($n = 1000$), `cadmium` appeared strongly correlated with tumour `malignancy` ($r = 0.8800$, $\rho = 0.8849$) compared to `benzene` ($r = 0.3847$, $\rho = 0.3765$). However, `cadmium` is heavily confounded by area `pollution_index` ($r = 0.9819$). 
Restricting the analysis to patients within a similar pollution band (`40 < pollution_index < 60`, $n = 199$) caused cadmium's correlation to drop sharply to $r = 0.3157$, while benzene's correlation jumped to $r = 0.7016$ ($p = 8.08 \times 10^{-31}$), proving that **benzene** is the true driver of malignancy while cadmium was merely a confounder.
* **Bonus (Category Unpredictability):** Computing Shannon entropy on the normalized class proportions of the heart disease target yielded $H \approx 0.995\text{ bits}$ (out of $1.000\text{ bit}$ maximum), showing that the classes are nearly evenly balanced (~54% vs ~46%) and highly unpredictable without clinical predictors.

**conclusion**
Checking variable distributions and normality first ensures the choice of appropriate statistical tests, while controlling for confounding variables is essential to avoid mistaking strong correlations for true causation.


## PW4 - Machine Learning: Supervised and Unsupervised:
**What i built:**
Built an end-to-end supervised and unsupervised machine-learning pipeline using `scikit-learn`, `pandas`, `numpy`, `matplotlib`, and `Snakemake`. In Session A, predicted concrete compressive strength (`fetch_concrete.py`, `sessionA.py`) using linear/polynomial regression and classified high-strength mixes ($\ge 40\text{ MPa}$) 
with KNN and Decision Trees (`results/A_metrics.csv`). In Session B (`sessionB.py`), discovered hidden chemical groupings in 178 Italian wines using PCA and K-Means clustering (`results/B_agreement.csv`), and automated the entire workflow with a `Snakefile` (`uv run snakemake --cores 1`).

**Session A (Concrete Compressive Strength — Supervised Learning):**
* **Variables & Cleaning (A1–A2):** UCI Concrete dataset (Yeh, 1998; 1030 rows, 0 missing values) with 7 ingredients in $\text{kg/m}^3$ (`cement`, `slag`, `ash`, `water`, `superplastic`, `coarse_agg`, `fine_agg`), curing `age` in days, and `strength` in MPa. Removed 25 exact duplicate rows (leaving 1005 unique mixes) before splitting so identical
 rows cannot leak across train and test sets and inflate evaluation scores. `coarse_agg` (~970) and `fine_agg` (~770) span much larger numerical scales than `superplastic` (~6), requiring standardisation. Exploratory plots (`results/A2_scatter_exploratory.png`) show a roughly linear positive trend with `cement` and a decelerating logarithmic growth with `age`.
* **Linear & Polynomial Regression (A3–A5):** Split 80/20 (`random_state=42`). Ordinary linear regression achieved test $R^2 \approx 0.58$ ($\text{RMSE} \approx 10.4\text{ MPa}$), with strong positive weights for `cement` and `age` and a negative weight for `water`. Plotting test residuals against $\log(\text{age})$ (`results/A4_residuals_vs_age.png`) revealed 
a systematic curved pattern, proving that a purely linear model underfits the non-linear hydration kinetics. Across polynomial degrees $d \in \{1, 2, 3, 4\}$, degree $d=2$ ($p=44$ features) gave the best balance (test $R^2 \approx 0.78$), whereas at $d=4$ ($p=494$ features vs. 804 training rows) severe overfitting occurred: training $R^2$ and training $R^2_{\text{adj}}$ 
remained artificially high while test $R^2$ collapsed, showing that adjusted $R^2$ on training data alone does not prevent overfitting.
* **Classification & Thresholds (A6–A7):** For binary grade prediction ($\text{strength} \ge 40\text{ MPa}$), sweeping $K$ (`results/A6_knn_sweep.png`) identified $K=5$ with `StandardScaler` as optimal (~84% test accuracy vs. ~77% without scaling, where large aggregate values dominate Euclidean distances); 5-split validation (`random_state=0..4`) showed a natural spread of ~3–4%. 
For Decision Trees (`results/A6_tree_sweep.png`), deeper trees widened the train–test overfitting gap; `max_depth=5` matched the unlimited tree's test accuracy while keeping rules readable, with the root split on curing `age` / `cement` making direct physical sense. On a construction site, False Positives (predicting $\ge 40\text{ MPa}$ for weak concrete) are safety-critical and controlled by **Precision**. 
Raising the probability threshold from `0.5` to `0.7`–`0.9` boosts Precision close to 1.0 at the cost of lower Recall (rejecting more acceptable batches).
* **Feature Importance & Physics Bonus (A8):** Standardised linear coefficients, Decision Tree entropy importances, and F1 permutation importances (`results/A8_feature_importance.png`) all agreed on `cement`, `age`, and `water` as the dominant drivers, matching concrete engineering principles—though high predictive importance alone does not prove causality without controlled intervention due to mix-design correlations. 
Replacing `age` with $\ln(\text{age})$ and `water` with the water-to-binder ratio $w/b = \text{water}/(\text{cement}+\text{slag}+\text{ash})$ raised plain linear regression test $R^2$ to ~0.79 using only 8 features instead of 44 polynomial terms.

**Session B (Wine Chemistry — Unsupervised Learning & Snakemake):**
* **Raw vs. Scaled PCA (B1–B3):** In the 178-wine dataset (13 chemical measurements), `proline` has a massive numerical range (~278–1680) compared to `nonflavanoid_phenols` (~0.13–0.66). Unscaled PCA was completely dominated by `proline` (PC1 captured >99.8% of raw variance purely due to units). After `StandardScaler`, PC1 (36.2%) and PC2 (19.2%) together captured 55.4% of total variance, and 8 components were required to reach 90% 
(`results/B3_scree_plot.png`). Positive PC1 loadings reflect high `flavanoids`, `total_phenols`, and `od280/od315`, while PC2 separates wines by `color_intensity`, `alcohol`, and `proline` vs. `hue` and `malic_acid`.
* **K-Means & The Reveal (B4–B6):** With `n_init=1`, different random seeds produced slightly varying inertias due to local minima, which `n_init=10` resolves by keeping the lowest-inertia run. The elbow curve (`results/B4_elbow_curve.png`) bends sharply at $k=3$ (minimising inertia alone would trivially pick $k=178$). Comparing cluster assignments against hidden grape cultivars (`results/B_agreement.csv`) gave **96.6% agreement** on scaled 
data (vs. ~70.2% on raw unscaled data and ~96.1% on scaled PC1–PC2), proving that the three cultivars have distinct chemical fingerprints.
* **Snakemake & Bonus (B7, Bonus):** Reproducing the entire lab requires one command: `uv run snakemake --cores 1`. Running it twice reports `Nothing to be done` because all outputs are up to date; editing a hyperparameter in `sessionA.py` reruns only `session_a`, leaving `fetch` and `session_b` untouched. Supervised KNN (`test_size=0.25`) reached ~95.6% accuracy on all 13 scaled features (and ~93.3% on PC1–PC2)—comparable to unsupervised agreement, 
though not strictly identical because supervised accuracy is evaluated on an unseen holdout split while K-Means agreement was computed in-sample with post-hoc label matching.

**conclusion**
Proper feature scaling, honest train/test validation, and domain-informed feature engineering prevent overfitting and false conclusions in supervised learning, while standardisation allows unsupervised methods like PCA and K-Means to uncover true underlying chemical structure automated reproducibly with Snakemake.