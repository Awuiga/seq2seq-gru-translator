# Publication verification

Awuiga trained five models and recorded losses, training times, BLEU and chrF. Codex loaded the five matching `model_<train_size>.pt` files from an isolated copy using `weights_only=True`. Evaluation ran once per checkpoint with the corresponding `train_limit` and the same fixed 1,000 pairs each time. All ten BLEU and chrF values matched the original CSVs exactly as parsed numbers. The original experiment records and the new evaluations are separate. No checkpoints were retrained. The evaluation and release configs were restored to `train_limit: null`.

`predict.py`, `test_model.py` and `test_dataset.py` ran against the full corpus configuration. The encoder shape check printed `[1, 32, 256]`. The dataset check computed a finite cross-entropy on randomly initialized weights. The README translation examples came from the full-size saved model.

The per-epoch losses are the original CSVs. The timing figures come from the supplied experiment notes. The five PNG plots use these reports and the new evaluation CSVs.

The checked ManyThings archive contained a byte-identical `rus.txt`. During verification, Codex ran the translator with demo prints disabled on import, used the configured seed of 42 for splitting and saved the new scores separately. The author's `src/data.py` uses a fixed split seed of 42. The author's `src/predict.py` prints examples on import and `src/evaluate.py` writes `result_<train_size>.csv`. Both original tests are included.

Evaluation used Python 3.13.2, PyTorch 2.10.0+cu126, pandas 3.1.1, scikit-learn 1.9.1, PyYAML 6.0.4 and SacreBLEU 2.6.0 on Windows with an RTX 2070. Figures used Matplotlib 3.11.2. The existing environment passed `pip check`. A fresh installation and new training runs are outside this verification.
