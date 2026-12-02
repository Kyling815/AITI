# Phase8 historical-regression scope clarification

post_test_development=true

The user explicitly authorized the complete existing software regression after
Phase8 training, including historical loader/preprocessing/untrained-forward
contract tests that touch canonical TEST. These are software-contract evidence
only, NOT Phase8 model-quality evaluation.

Phase8 BEST/FINAL weights MUST NEVER inference on canonical TEST or produce any
TEST Dice/IoU/F1/Recall/confusion matrix. No regression results may tune/select/
compare quality or change the model. Phase8 quality evidence is TRAIN/VALIDATION
only. The Phase7 test-consumption ledger remains immutable.

This clarification does not authorize any new architecture/training phase,
production activation, FP16, or reuse of TEST as a fresh holdout.
