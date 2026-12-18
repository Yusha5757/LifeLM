# Evaluating classification and generalization

Precision is the fraction of predicted positives that are truly positive. Recall is the fraction of actual positives that are predicted positive. With 8 true positives, 2 false positives, and 4 false negatives, precision is 8/10 = 0.8 and recall is 8/12 = 2/3.

Overfitting occurs when a model learns patterns specific to the training data that do not generalize. Use training data to fit the model, validation data to choose settings, and a separate test set to measure the resulting system. Fit preprocessing on the training set and apply the fitted transformation to later partitions. Group duplicate examples before splitting to keep copies out of different partitions.

The value for precision in this example is 0.8.
