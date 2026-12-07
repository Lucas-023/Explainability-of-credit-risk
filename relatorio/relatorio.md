# Explainability of a credit-risk model (Challenge 1)

Lucas Barcelos — December 2026

Provided CatBoost model (189 trees), synthetic data. `README.md` lists commands, seeds, ids and parameters. Parameters were fixed on the validation set before using the test set; later additions are flagged.

## 1. Method and scale

We use CatBoost 1.2.8's native TreeSHAP in **path-dependent** mode (`ShapValues`, `Regular`, 2 threads). It splits each company's prediction into one contribution per feature (phi). For the effect of "not knowing" a feature, it follows the training proportions at each tree split: the reference is implicit. `Regular` gives exact Shapley values for this definition and is deterministic; CatBoost's `Exact` mode uses another definition (close to the interventional) and was not used. The explanation is in **log-odds**: base + sum of phi = model log-odds (max error 3e-15), and the probability is the sigmoid of that total. The base is −1.37 (≈ 20%). As a control, we ran the **interventional** mode, which replaces the feature with real values from training companies (reference: the full training set, 12,600). We chose path-dependent before using the test set (native, deterministic, no sampled reference); sections 3–5 confirm it on the test set: neither mode dominates in fidelity, stability is nearly equal, and the interventional costs 14–105× more.

## 2. Three cases

From the test set we picked the company closest to the 10th, 50th and 90th percentiles of predicted risk (tie-break: smallest id). The criterion was fixed before the explanations and does not use the label. Risk = chance of a 30+ day delay within 90 days.

| | Low: S0007173 | Intermediate: S0016371 | High: S0005455 |
|---|---|---|---|
| Predicted risk (log-odds) | 6.4% (−2.67) | 18.0% (−1.52) | 53.5% (+0.14) |
| 1st factor (phi) | amount requested R$ 147k: +1.02 ↑ | revenue −15% in 3 months: +0.36 ↑ | 1 delay in 12 months: +0.41 ↑ |
| 2nd | monthly revenue R$ 154k: −0.54 ↓ | debt burden 5%: −0.33 ↓ | revenue −14% in 3 months: +0.34 ↑ |
| 3rd | debt burden 1%: −0.50 ↓ | no delays: −0.31 ↓ | profit margin 12%: +0.23 ↑ |
| 4th | average balance R$ 84k: −0.40 ↓ | amount requested R$ 6.7k: −0.20 ↓ | fixed expenses R$ 1.8k: +0.17 ↑ |
| 5th | revenue +18% in 3 months: −0.30 ↓ | average balance R$ 4.7k: +0.14 ↑ | monthly revenue R$ 9.1k: +0.16 ↑ |
| other 14 | −0.57 ↓ | +0.19 ↑ | +0.20 ↑ |

Base −1.37 + column = log-odds; phi are log-odds, not percentage points. Debt burden: revenue share paid in debt. ↑ raises, ↓ lowers risk.

**For readers who do not know the method** (the model's starting point is about 20%):

- **Low, 6.4%, at the edge of the lowest 10%.** It bills R$ 154k a month, almost none of its revenue goes to debt, it has a good cash balance and revenue grew. The R$ 147k request raises the estimate, but it is less than one month of revenue, and the high revenue offsets part of that effect.
- **Intermediate, 18%, near the middle.** The 15% drop in revenue raised the risk. Little debt, no delays in the year and a small request lowered it; one side offset the other.
- **High, 53.5%, at the edge of the highest 10%.** There is no single reason. A delay in the last year, revenue down 14%, a low profit margin and small size add up.

Among the 270 companies with the closest estimates to each case, 4, 18 and 51 in 100 defaulted. Calibration on the test set is reasonable (mean error of 2.5 points over 10 bins), though at low risk the model slightly overestimates (4 in 100 vs 6.4%). A company's label is not its probability: the high-risk company did not default, and a single outcome neither confirms nor refutes 53%. **The explanations say how the model reached the number, not what causes default.** Low expenses weigh against the high case because the model uses them as an indirect signal of size (Spearman 0.91 with revenue in training), not because spending more would reduce risk.

## 3. Fidelity

**Criterion.** For each case we draw 100 feature groups (size 1 to 19) and "remove" each group by replacing its values with those of 4,000 training companies and averaging. Per case, we compute the Pearson correlation between the actual log-odds change and the group's sum of phi. **It measures** whether the explanation predicts how the model reacts to removing features; **it does not measure** usefulness, causality or stability. **Assumption:** the removal must be reasonable. Independent (marginal) removal ignores correlations: 24% of the generated companies break data-dictionary rules (45% including an exact relation of the generator). So, **after seeing the test set**, we repeated it discarding impossible companies and using the 100 most similar neighbors.

| Median over 200 test cases | marginal | marginal without impossible | conditional (neighbors) |
|---|---|---|---|
| path-dependent: correlation (relative error*) | 0.987 (0.14) | 0.933 | 0.902 (0.39) |
| interventional: correlation | 0.992 | 0.926 | 0.877 |
| control: phi shuffled across features | 0.248 | 0.293 | 0.262 |

The explanation clearly beats a weak control (which keeps the sum of phi). Correlation hides scale: in the conditional case, the sum of phi is off by 39% of the typical effect (*mean |error| / mean |effect|; shuffled control: 0.94). For groups of 1 to 3 features, the size a lay reader sees, the median error is 0.03 log-odds (marginal removal). Within each operator there is a winner (interventional in 99.5% of cases under marginal removal, which matches its definition; path-dependent in 96.5% under conditional), but none wins everywhere: **each method's fidelity depends on how "removing" is defined**.

## 4. Stability

Repeating gives identical results (also with 1, 2 or 8 threads), which only proves there is no randomness: the model is a step function, and a tiny change can cross a split threshold. For 200 cases we generated 50 perturbed versions: monetary values and months ×(1 ± up to 5%); fractions ± up to 5% of the training standard deviation. Sector, channel, term, delays and inquiries stayed fixed. Values were clipped to the dictionary ranges; versions breaking a plausibility rule were redrawn (8.7%). ±5% is ordinary monthly variation, but independent changes to correlated fields can still be rare combinations. Main measure: Spearman between original and perturbed |phi|. **Expected:** changes between nearly tied factors (difference < 0.05 log-odds) or when the prediction changes a lot (> 0.20). **Problematic:** flipping the sign of a top-5 factor with |phi| > 0.10, or reordering the top-3 with no tie or prediction change.

At the median, 5 of the 189 trees change leaf and Spearman is 0.986. No sign flipped. The top-3 changed in 10% of perturbations, almost always due to ties, and 0.1% were problematic. All had gaps of 0.06 to 0.11, just above the tie threshold (0.05): the count depends on that threshold. With 10% perturbation: Spearman 0.970, 0.6% problematic and 2 of 10,000 versions with a sign flip. Weak point: the 5 factors shown to a lay reader change in 14% of the 5% perturbations. In the high case, expenses (+0.167), revenue (+0.164) and volatility (+0.152) nearly tie for 4th to 6th place, and the top-5 changes in 60% of versions.

## 5. Runtime

Median of 3 repetitions after warm-up; AMD Ryzen 7 5700U laptop, 5.6 GB, Python 3.12.10, catboost 1.2.8, 2 threads; the path-dependent has no reference sample.

| Step | Time |
|---|---|
| Setup: imports, model and data (fresh process: 1.3 s) | 0.8 s |
| Explain 1 company alone (+ ~5 ms to build the input) | 4.0 ms |
| Explain in a batch of 1,000 | 0.16 ms per company |
| Evaluate fidelity for 1 case (section 3) | 734 ms |

Cost per company depends on batch size: above 61 companies per call, CatBoost precomputes all leaves and then only looks them up (the call costs ~120–160 ms), without changing the values. **Cost × quality:** the interventional (12,600 reference) costs 93 ms alone and 17 ms in a batch. Cutting its reference to 2,000 companies reduces cost 3 to 7 times but changes the top-3 in 4% of cases; with 100 companies, in 24%, and the result depends on the draw. **Limitation:** laptop with other programs open; absolute times hold only for this machine, and even ratios vary (8 threads made the interventional 3 to 4× slower).

## 6. Critique and improvement

(i) **Synthetic data:** the target comes from a noisy formula and relations are exact, so the results hold for this model, not for real credit. (ii) **Correlation:** independent removal creates impossible companies and changes which method looks more faithful. Amount requested and revenue move together (Spearman 0.83), and the model splits the size effect into +1.02 and −0.54 (low case). Seven features absent from the target formula receive 7.6% of the attribution on the test set. For expenses, which track margin and size, this is use as an indirect signal; for the others, it may be noise. (Apart from one plausibility rule, the generator was used only for this check.) (iii) **Reference:** the path-dependent one is implicit and hard to explain to a lay reader; a small random one changes the answer. (iv) **Fidelity × usefulness:** high fidelity shows the explanation tracks the model, not that it helps the reader; we did not test with lay users (lack of time and structure). (v) **Stability:** the overall order holds, but the 5-factor list changes under near ties. (vi) **Causality:** factors describe the model, not what reduces real risk.

**Improvement (hypothesis to test):** explain by **feature groups defined in advance**, such as repayment capacity (revenue, debt, debt burden, amount requested, expenses, term), summing their phi. We expect fewer near-tie swaps (expenses × revenue), fewer impossible companies and fewer items to read. We would test it by redoing sections 3 and 4 with groups and with **lay users**.
