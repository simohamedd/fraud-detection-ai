# Fraud Detection AI

[![Build and test](https://github.com/simohamedd/fraud-detection-ai/actions/workflows/build.yml/badge.svg)](https://github.com/simohamedd/fraud-detection-ai/actions/workflows/build.yml)

Detects fraudulent card transactions with a logistic regression model written from scratch in Java: no ML libraries, just the maths.

## How it works
1. **Data:** `SyntheticData` generates realistic card transactions where about 3% are fraud. Fraud tends to be larger, at night, far from home, online, at risky merchants and in bursts, with plenty of overlap.
2. **Features:** log amount, night-time flag, log distance from home, merchant risk, online flag, purchases in the last hour.
3. **Scaling:** `StandardScaler` puts every feature on the same scale, fitted on training data only.
4. **Model:** `LogisticRegression` trained by mini-batch gradient descent with L2 regularisation. Fraud examples are weighted up so the rare class isn't ignored. That weighting would also inflate every probability (it multiplies the learned odds by about 32), so the bias is corrected by log(weight) after training: a transaction scored at 20% risk really is fraud about one time in five. The model and scaler reject bad input with an `IllegalArgumentException` rather than training on it: an empty or ragged table, labels that don't match the rows, a NaN or infinite feature (one NaN used to turn every weight into NaN, so every purchase was approved), a row of the wrong width at scoring time, and a non-positive learning rate, negative L2 strength or zero epochs.
5. **Threshold:** chosen on a separate validation set to maximise F1. Both training and calibration need at least one fraud and one genuine purchase, and throw an `IllegalArgumentException` otherwise; a failed calibration keeps the previous threshold. If you'd rather work to a recall target, `calibrateForRecall(validation, 0.9)` picks the highest threshold that still catches 90% of the validation fraud, so there are as few false alarms as that target allows.
6. **Explanations:** `explain()` breaks each score into how much every signal raised or lowered the risk, so an analyst can see why a payment was blocked. The contributions are measured from `baselineLogOdds()`, the log-odds of a purchase with every signal at its training average (`baselineRisk()` gives it as a probability), and the baseline plus all the contributions is exactly the transaction's log-odds, so the explanation accounts for the whole score.
7. **Feature importance:** `permutationImportance(test, 5, seed)` shuffles one signal at a time across a held-out set and reports how much average precision drops, averaged over 5 shuffles. The weights only say how the model combines scaled features; this says how much each signal actually helps catch fraud on unseen data, and a drop near zero marks a signal the model could do without.
8. **Saving:** `save()` and `load()` store the trained model as a small text file, so it can score new transactions without retraining.
9. **Evaluation:** precision, recall, F1, Matthews correlation, confusion matrix, ROC AUC and average precision on a test set the model never saw. At the chosen threshold, the Matthews correlation coefficient is the one number that uses all four cells of the confusion matrix: approving everything gets 97% accuracy but an MCC of 0, and unlike F1 it also rewards passing genuine purchases cleanly. With only 3% fraud, average precision (the area under the precision-recall curve) is the stricter measure: a model that guesses at random gets about 0.03 rather than ROC AUC's 0.5. `Metrics.precisionRecallCurve(scores, labels)` gives the curve itself, one point per distinct score with the threshold, the number of alerts, precision and recall, so the trade-off can be plotted or read off before choosing a threshold; the step area under its points is exactly the average precision. Both of those only judge the ranking, so log loss is reported too: it checks the risk percentages themselves and punishes confident mistakes. To see where the percentages are off, `Metrics.calibrationTable` groups test purchases by predicted risk and compares the average prediction in each group with the share that really was fraud, and `Metrics.expectedCalibrationError` sums up the gaps (weighted by group size) in one number. The demo prints both; on the demo data the error is well under one percentage point. The test set holds fewer than 200 frauds, so `Bootstrap.interval(scores, labels, Metrics::averagePrecision, 1000, 0.95, seed)` resamples it 1,000 times (fraud and genuine purchases separately, so each resample keeps the same fraud rate) and gives the range the metric falls in 95% of the time; the demo prints these intervals for ROC AUC, average precision and recall. Two runs whose intervals overlap heavily aren't meaningfully different.

## Checking training converged
Training runs a fixed 40 epochs. To check that's enough, `trainingLoss()` gives the training objective (class-weighted log loss plus the L2 penalty) after each epoch. It should drop quickly and then level off: on the demo data it falls from about 0.11 after the first epoch to 0.065, and moves by less than 0.001 over the last five. A loss still falling at the end means more epochs would help; one that jumps around means the learning rate is too high. The history isn't saved with the model, so a loaded detector returns an empty array.

Rather than guess the number of epochs, `FraudDetector.train(train, validation, seed)` lets a held-out set decide. After every epoch it measures the log loss on the validation set (using the corrected probabilities the detector will actually report), stops once that hasn't improved for 5 epochs in a row (or after 200), and keeps the weights from the best epoch. `validationLoss()` gives the loss after each epoch and `bestEpoch()` the one that was kept. On the demo data the validation loss bottoms out after about 18 epochs, so training stops at 23 with the same test log loss and average precision as the fixed 40. The validation set is only scored, never trained on, so it can still be used to calibrate the threshold afterwards.

## Choosing a threshold by cost
F1 and recall targets count every fraud the same, but letting a £900 fraud through is much worse than missing a £9 one. `calibrateForCost(validation, 5)` picks the threshold with the lowest total cost on the validation set, where each missed fraud loses its amount and each false alarm costs £5 to review. `Metrics.minCostThreshold` and `Metrics.cost` do the same for any scores, labels and per-transaction costs. On the demo data this roughly halves the cost of the F1 threshold, by accepting more false alarms in exchange for missing fewer of the large frauds.

## Working to an alert budget
A review team can only look at so many alerts. `calibrateForAlertRate(recent, 0.01)` picks the lowest threshold that flags at most 1% of the given transactions, and `Metrics.thresholdForAlertRate` does the same for any scores. Labels aren't needed, so it can be recalibrated on recent traffic. The budget is exact on the transactions it was set on and approximate on new ones (the demo flags 5.4% of the test set against a 5% budget), so leave a little headroom. Tied scores are flagged together, so a tie that would go over the budget is left out and slightly fewer alerts than the budget may be raised. The demo prints what recall and precision a 5% budget gets on the test set; a budget below the fraud rate (about 3%) can only catch part of the fraud however good the model is.

## Watching for drift
The threshold is only as good as the traffic it was tuned on. `Metrics.populationStabilityIndex(reference, recent, 10)` compares two sets of scores, say the validation set's and this week's, by cutting the reference into ten equal-sized groups at its quantiles and measuring how much the share of recent scores in each group has moved. No labels are needed, so it flags a shift before any fraud is confirmed. The usual reading is below 0.1 stable, 0.1 to 0.25 worth a look, and above 0.25 time to recalibrate or retrain. The demo prints the PSI of the test set against validation (close to zero, since both come from the same generator) and of the same purchases with every amount tripled, which is well past 0.25.

A drifting score says something changed but not what. `FraudDetector.featureDrift(reference, recent, 10)` runs the same index on each input signal and lists them biggest shift first, so you can see whether it's amounts, distance, online share or something else that moved. Signals with only a few distinct values (night time, online, purchases in the last hour) get one group per value rather than quantile cuts: only about 5% of purchases are at night, so ten quantile cuts would all land on "not night" and a jump to 30% night-time traffic would never show. The demo prints the signal behind the tripled-amounts shift, which is log amount.

## Run
```bash
mvn -q compile exec:java
```
Prints the test results, the weight the model gives each signal, and scores two example purchases.

## Test
```bash
mvn test
```

## Licence
MIT. See [LICENSE](LICENSE).
