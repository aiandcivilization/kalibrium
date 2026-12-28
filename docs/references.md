# References & Papers

Complete catalog of the **40 verified arXiv preprints** and **classic peer-reviewed methods** implemented or referenced in **Kalibrium**. Every arXiv ID below was verified directly against the official arXiv Atom API (`export.arxiv.org`).

---

## Losses & Imbalanced Multi-Label Learning

| arXiv ID | Authors & Year | Paper | Module(s) |
|---|---|---|---|
| [1708.02002](https://arxiv.org/abs/1708.02002) | Tsung-Yi Lin et al. (2017) | *Focal Loss for Dense Object Detection* | `technique_losses`, `techniques` |
| [2007.09654](https://arxiv.org/abs/2007.09654) | Tong Wu et al. (2020) | *Distribution-Balanced Loss for Multi-Label Classification in Long-Tailed Datasets* | `technique_losses`, `techniques` |
| [2009.14119](https://arxiv.org/abs/2009.14119) | Emanuel Ben-Baruch et al. (2020) | *Asymmetric Loss For Multi-Label Classification* (ASL & Adaptive ASL) | `technique_losses`, `techniques` |
| [2109.04712](https://arxiv.org/abs/2109.04712) | Yi Huang et al. (2021) | *Balancing Methods for Multi-label Text Classification with Long-Tailed Class Distribution* | `technique_losses`, `techniques` |
| [2203.16427](https://arxiv.org/abs/2203.16427) | Jiawei Ren et al. (2022) | *Balanced MSE for Imbalanced Visual Regression* | `technique_losses`, `techniques` |
| [2208.02955](https://arxiv.org/abs/2208.02955) | Jianlin Su et al. (2022) | *ZLPR: A Novel Loss for Multi-label Classification* | `technique_losses`, `techniques` |
| [2212.00552](https://arxiv.org/abs/2212.00552) | Nankai Lin et al. (2022) | *An Effective Deployment of Contrastive Learning in Multi-label Text Classification* (JSCL) | `technique_losses`, `techniques` |
| [2404.08720](https://arxiv.org/abs/2404.08720) | Alexandre Audibert et al. (2024) | *Exploring Contrastive Learning for Long-Tailed Multi-Label Text Classification* (ABALONE / MSC) | `technique_losses`, `technique_modules`, `techniques` |

## Ordinal, Regression & Probabilistic Heads

| arXiv ID | Authors & Year | Paper | Module(s) |
|---|---|---|---|
| [1901.07884](https://arxiv.org/abs/1901.07884) | Wenzhi Cao et al. (2019) | *Rank consistent ordinal regression for neural networks with application to age estimation* (CORAL) | `technique_losses`, `technique_modules`, `techniques` |
| [2111.08851](https://arxiv.org/abs/2111.08851) | Xintong Shi et al. (2021) | *Deep Neural Networks for Rank-Consistent Ordinal Regression Based On Conditional Probabilities* (CORN) | `technique_losses`, `technique_modules`, `techniques` |
| [2403.03950](https://arxiv.org/abs/2403.03950) | Jesse Farebrother et al. (2024) | *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL* (HL-Gauss) | `technique_losses`, `technique_modules`, `techniques` |
| [2510.11160](https://arxiv.org/abs/2510.11160) | Jens Van Nooten et al. (2025) | *One Size Does Not Fit All: Exploring Variable Thresholds for Distance-Based Multi-Label Text Classification* | `technique_modules`, `techniques` |
| [2512.12677](https://arxiv.org/abs/2512.12677) | Amirhossein Yousefiramandi & Ciaran Cooney (2025) | *Fine-Tuning Causal LLMs for Text Classification: Embedding-Based vs. Instruction-Based Approaches* | `techniques` |

## Optimizers, Regularization & Training Dynamics

| arXiv ID | Authors & Year | Paper | Module(s) |
|---|---|---|---|
| [1711.05101](https://arxiv.org/abs/1711.05101) | Ilya Loshchilov & Frank Hutter (2017) | *Decoupled Weight Decay Regularization* (AdamW) | `technique_optimizers`, `vendor/c_optim/c_adamw`, `techniques` |
| [1905.09788](https://arxiv.org/abs/1905.09788) | Hiroshi Inoue (2019) | *Multi-Sample Dropout for Accelerated Training and Better Generalization* | `technique_modules`, `techniques` |
| [2106.14448](https://arxiv.org/abs/2106.14448) | Xiaobo Liang et al. (2021) | *R-Drop: Regularized Dropout for Neural Networks* | `technique_modules`, `technique_trainer`, `techniques` |
| [2405.15682](https://arxiv.org/abs/2405.15682) | Aaron Defazio et al. (2024) | *The Road Less Scheduled* (Schedule-Free AdamW) | `technique_optimizers`, `technique_trainer`, `techniques` |
| [2409.03137](https://arxiv.org/abs/2409.03137) | Matteo Pagliardini et al. (2024) | *The AdEMAMix Optimizer: Better, Faster, Older* | `technique_optimizers`, `techniques` |
| [2409.11321](https://arxiv.org/abs/2409.11321) | Nikhil Vyas et al. (2024) | *SOAP: Improving and Stabilizing Shampoo using Adam* | `technique_optimizers`, `techniques` |
| [2411.16085](https://arxiv.org/abs/2411.16085) | Kaizhao Liang et al. (2024) | *Cautious Optimizers: Improving Training with One Line of Code* (C-AdamW) | `technique_optimizers`, `techniques` |
| [2502.16982](https://arxiv.org/abs/2502.16982) | Jingyuan Liu et al. (2025) | *Muon is Scalable for LLM Training* | `technique_optimizers`, `techniques` |
| [2507.07101](https://arxiv.org/abs/2507.07101) | Martin Marek et al. (2025) | *Small Batch Size Training for Language Models: When Vanilla SGD Works, and Why Gradient Accumulation Is Wasteful* | `technique_trainer` |

## Calibration, Thresholding & Conformal Prediction

| arXiv ID | Authors & Year | Paper | Module(s) |
|---|---|---|---|
| [1402.1892](https://arxiv.org/abs/1402.1892) | Zachary Chase Lipton et al. (2014) | *Thresholding Classifiers to Maximize F1 Score* | `multilabel_thresholds`, `techniques` |
| [1807.00263](https://arxiv.org/abs/1807.00263) | Volodymyr Kuleshov et al. (2018) | *Accurate Uncertainties for Deep Learning Using Calibrated Regression* | `calibration` |
| [1905.03222](https://arxiv.org/abs/1905.03222) | Yaniv Romano et al. (2019) | *Conformalized Quantile Regression* (CQR) | `conformal`, `technique_losses`, `techniques` |
| [2202.08756](https://arxiv.org/abs/2202.08756) | Vilde Jensen et al. (2022) | *Ensemble Conformalized Quantile Regression for Probabilistic Time Series Forecasting* | `conformal` |
| [2606.24959](https://arxiv.org/abs/2606.24959) | Stefan Haas et al. (2026) | *Reliable Conformal Prediction for Ordinal Classification Using the Ranked Probability Score* | `conformal`, `technique_losses`, `techniques` |
| [2609.26468](https://arxiv.org/abs/2609.26468) | Sophie Henning et al. (2026) | *How to Estimate Whether You Have Found Several Needles in a Haystack: Measuring Calibration in Multi-Label Text Classification* | `multilabel_thresholds`, `techniques` |

## Normalization, Transforms & Feature Selection

| arXiv ID | Authors & Year | Paper | Module(s) |
|---|---|---|---|
| [2004.00668](https://arxiv.org/abs/2004.00668) | Ian Covert et al. (2020) | *Understanding Global Feature Contributions With Additive Importance Measures* (SAGE) | `feature_selection.importance` |
| [2511.20508](https://arxiv.org/abs/2511.20508) | Elise Zhang et al. (2025) | *Causal Feature Selection for Weather-Driven Residential Load Forecasting* | `feature_selection.causal` |
| [2603.11869](https://arxiv.org/abs/2603.11869) | Gaspard Berthelier et al. (2026) | *On the Role of Reversible Instance Normalization* | `transforms.standard`, `transforms.causal` |
| [2605.10823](https://arxiv.org/abs/2605.10823) | Shun Zhang & Yuyang Xiao (2026) | *NoRIN: Backbone-Adaptive Reversible Normalization for Time-Series Forecasting* (Johnson $S_U$) | `transforms.johnson` |
| [2606.09954](https://arxiv.org/abs/2606.09954) | Samy-Melwan Vilhes et al. (2026) | *Does Normalization Choice Matter for Causal Large Time-Series Models?* (`Causal+sinh^-1`, `Prefix@k`) | `transforms.causal` |
| [2610.01465](https://arxiv.org/abs/2610.01465) | Aitor Ciarreta et al. (2026) | *A distributional modelling approach with application to electricity price forecasting* (JSU, SHASH) | `transforms.johnson`, `transforms.nonlinear` |

## HPO, PEFT & GPU Kernels

| arXiv ID | Authors & Year | Paper | Module(s) |
|---|---|---|---|
| [2012.03826](https://arxiv.org/abs/2012.03826) | Alexander I. Cowen-Rivers et al. (2020) | *HEBO: Pushing The Limits of Sample-Efficient Hyperparameter Optimisation* | `hpo`, `techniques` |
| [2305.14314](https://arxiv.org/abs/2305.14314) | Tim Dettmers et al. (2023) | *QLoRA: Efficient Finetuning of Quantized LLMs* | `techniques` |
| [2307.08691](https://arxiv.org/abs/2307.08691) | Tri Dao (2023) | *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* | `techniques` |
| [2405.09673](https://arxiv.org/abs/2405.09673) | Dan Biderman et al. (2024) | *LoRA Learns Less and Forgets Less* | `techniques` |
| [2407.08608](https://arxiv.org/abs/2407.08608) | Jay Shah et al. (2024) | *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision* | `techniques` |
| [2410.10989](https://arxiv.org/abs/2410.10989) | Pin-Lun Hsu et al. (2024) | *Liger Kernel: Efficient Triton Kernels for LLM Training* | `techniques` |

---

## Classic Peer-Reviewed Foundations (Non-arXiv)

| Method | Reference | Module(s) |
|---|---|---|
| **Chatterjee's ξ rank correlation** | Chatterjee, S. (2021). *A New Coefficient of Correlation*. Journal of the American Statistical Association (JASA), 116(536). | `feature_selection.redundancy` |
| **mRMR (MID / MIQ)** | Peng, H., Long, F., & Ding, C. (2005). *Feature Selection Based on Mutual Information*. IEEE TPAMI, 27(8). | `feature_selection.mrmr` |
| **PCMCI / PCMCI+** | Runge, J. et al. (2019). *Detecting and quantifying causal associations in large nonlinear time series datasets*. Science Advances, 5(11). | `feature_selection.causal` |
| **Beta calibration** | Kull, M., Silva Filho, T. M., & Flach, P. (2017). *Beta calibration: a well-founded and easily implemented improvement on logistic calibration for binary classifiers*. AISTATS. | `calibration` |
| **Iterative multi-label stratification** | Sechidis, K., Tsoumakas, G., & Vlahavas, I. (2011). *On the Stratification of Multi-Label Data*. ECML PKDD. | `splits.MultilabelStratifiedKFoldSplitter` |
| **Purged & embargoed CV** | López de Prado, M. (2018). *Advances in Financial Machine Learning* (Ch. 7). Wiley. | `splits.PurgedTimeSeriesSplitter`, `leakage_audit.LeakageAuditor` |
| **Diebold-Mariano test** | Diebold, F. X. & Mariano, R. S. (1995). *Comparing Predictive Accuracy*. JBES, 13(3). | `significance.PairedSignificanceTester` |
| **Newey-West HAC variance** | Newey, W. K. & West, K. D. (1987). *A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix*. Econometrica, 55(3). | `significance.PairedSignificanceTester` |
| **HLN small-sample correction** | Harvey, D., Leybourne, S., & Newbold, P. (1997). *Testing the equality of prediction mean squared errors*. International Journal of Forecasting, 13(2). | `significance.PairedSignificanceTester` |
| **Holm-Bonferroni (FWER)** | Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure*. Scandinavian Journal of Statistics, 6(2). | `significance.MultipleTestingAdjuster` |
| **Benjamini-Hochberg (FDR)** | Benjamini, Y. & Hochberg, Y. (1995). *Controlling the False Discovery Rate*. JRSS Series B, 57(1). | `significance.MultipleTestingAdjuster` |
| **Permutation p-value smoothing** | Phipson, B. & Smyth, G. K. (2010). *Permutation P-values Should Never Be Zero*. SAGMB, 9(1). | `significance.PairedSignificanceTester` |

---

## Citation Integrity Note

> [!NOTE]
> During automated verification against `export.arxiv.org`, one docstring reference in `src/kalibrium/technique_trainer.py` (`arXiv:2509.11579`, commented next to "hybrid MSC") resolved to an unrelated paper (*Group Survival Probability under Contagion in Microlending*). It is intentionally excluded from the verified table above pending manual replacement with the intended paper ID.
