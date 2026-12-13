# Seq2Seq GRU Translator

[Русский](README.md) · **English**

An English-to-Russian translator built in PyTorch with a GRU encoder and decoder. This project measures how translation quality and training time change when the same model is trained on progressively larger subsets of a parallel corpus.

The largest run used **428,319 sentence pairs** and reached **24.31 BLEU** and **48.53 chrF** on a fixed sample of 1,000 held-out pairs. The model translates some short phrases well, while longer examples show omissions and changes in meaning.

## Architecture

```mermaid
flowchart LR
    A["English tokens + EOS"] --> B["English embedding"]
    B --> C["GRU encoder · packed sequence"]
    C -->|"Final hidden state"| D["GRU decoder"]
    E["Russian embedding · SOS and previous tokens"] --> D
    D --> F["Linear projection · Russian vocabulary"]
    F --> G["Next-token logits"]
```

The encoder packs inputs so padding does not affect its final state. A single 256-dimensional state initializes the decoder. During training and validation, the decoder receives the right-shifted reference through teacher forcing. Cross-entropy ignores padding, and the checkpoint with the lowest validation loss is saved.

At inference, the decoder starts with `<SOS>` and feeds its highest-scoring token back at every step. It stops at `<EOS>` or after 30 generated tokens. Detokenization joins tokens and removes spaces before common punctuation.

## Data pipeline

- The corpus contains 536,124 English–Russian pairs. Filtering sentences with more than 15 whitespace-delimited words on either side leaves 534,565 pairs.
- Splits are grouped by the exact English source string with seed 42. The full split contains 428,319 training pairs, 52,986 validation pairs and 53,260 test pairs. The same English string stays within one split.
- The training partition is shuffled once with the same seed. The smaller runs take nested prefixes of this ordering, so the held-out splits are shared.
- A regular expression lowercases text and separates words and punctuation. English and Russian vocabularies contain 16,563 and 55,858 entries, including `<PAD>`, `<UNK>`, `<SOS>` and `<EOS>`. Both vocabularies are built from the full training partition and shared across all five runs. The small runs therefore have access to the full training vocabulary, while parameter updates use only the selected pairs.
- `TranslationDataset` creates source tokens, decoder inputs and shifted targets. `collate_fn` pads each stream to its longest sequence in that batch.

The verified corpus is the ManyThings English–Russian export from Tatoeba, dated 2026-02-13. The data notes include its hash and attribution requirements. [Corpus and attribution](data/README.md)

## My experiment

Each model was trained from scratch with the same settings. The training time is the recorded loop time, including epoch validation, on an **NVIDIA GeForce RTX 2070 (8 GB)**.

| Setting | Value |
|---|---:|
| Epochs | 5 |
| Batch size | 32 |
| Embedding dimension | 128 |
| GRU hidden size | 256 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Seed | 42 |
| Decoding | Greedy, up to 30 tokens |
| Test sample | 1,000 pairs, fixed seed 42 |

Five epochs give every run the same number of passes over its own subset. **The number of optimizer updates differs**, from 1,565 for 10K pairs to 66,925 for the full training set. The study measures scaling at a fixed epoch count. Data volume and update count both change.

## Results

I trained five models, recording per-epoch losses, training times, BLEU and chrF. Each evaluation used the same 1,000 test pairs and one reference per pair.

### Additional verification by Codex

Codex reevaluated all five checkpoints using SacreBLEU 2.6.0 with default corpus BLEU and chrF settings. The scores matched my original results at full CSV precision. The figures use my logs and the verification scores. [Original results](reports/original) · [Reevaluated results](reports/detokenized)

| Training pairs | Optimizer updates | Train loss | Validation loss | BLEU | chrF | Minutes |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 1,565 | 2.3240 | 3.8190 | 4.85 | 18.48 | 1.57 |
| 30,000 | 4,690 | 1.4489 | 2.9686 | 8.22 | 26.18 | 2.78 |
| 100,000 | 15,625 | 0.9763 | 2.1291 | 15.16 | 37.42 | 6.93 |
| 200,000 | 31,250 | 0.9396 | 1.7167 | 19.01 | 43.99 | 13.27 |
| 428,319 | 66,925 | 0.9473 | 1.3919 | 24.31 | 48.53 | 27.52 |

Losses are from epoch 5 in the original logs. They are means of batch cross-entropies with padding ignored. Validation loss reached its minimum at epoch 5 in each run. Scores were computed on the held-out sample using autoregressive translations.

BLEU and chrF rise across all five sizes and validation loss falls. The largest run improves by 19.46 BLEU and 30.05 chrF over the 10K run, with training time rising from 1.57 to 27.52 minutes. Its final train loss is slightly above the 200K run's even as validation loss improves. Train losses summarize different subsets, so the held-out columns are the more direct comparison. The table gives one run per size on this corpus and test sample.

![BLEU by training corpus size](reports/figures/bleu.png)

![chrF by training corpus size](reports/figures/chrf.png)

![Validation loss by training corpus size](reports/figures/validation-loss.png)

![Training and validation loss by epoch for all five runs](reports/figures/loss-by-epoch.png)

![Training time by training corpus size](reports/figures/training-time.png)

## Translation examples

These are actual greedy outputs from the 428,319-pair checkpoint. The prompts are selected illustrations. Short phrases may occur in training.

| English input | Model output | Observation |
|---|---|---|
| I love you. | я люблю тебя. | Preserves the meaning. The exact source occurs in train. |
| The weather is beautiful today. | погода сегодня прекрасная. | Preserves the subject and time. |
| My brother bought a new car yesterday. | мой брат купил новый автомобиль. | Drops “yesterday”. |
| The submarine might have already left the harbor. | запах уже может быть, пока уехал. | Loses the subject and the meaning. |
| If the train is cancelled, we can take a bus instead. | если мы можем сесть, то, мы можем поехать на поезде. | Changes the condition and substitutes a train for the bus. |

## Run locally

The reevaluation used Windows, Python 3.13.2 and PyTorch 2.10.0+cu126. The scripts choose CUDA when available and otherwise use CPU. Use compatible PyTorch wheels for your platform. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```powershell
git clone https://github.com/Awuiga/seq2seq-gru-translator.git
cd seq2seq-gru-translator
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

Invoke-WebRequest 'https://www.manythings.org/anki/rus-eng.zip' -OutFile rus-eng.zip
Expand-Archive rus-eng.zip -DestinationPath data
Get-FileHash data/rus.txt -Algorithm SHA256
```

Compare the hash against the data notes before reproducing the benchmark. If a later archive has different bytes or row order, it can change the split and the token-to-ID mapping. The checkpoints contain model weights and depend on rebuilding the original vocabularies. [Expected hash](data/README.md)

Run commands from the repository root. Set `train_limit` in `config.yaml` to `10000`, `30000`, `100000`, `200000` or `null` for the full training partition. For each size:

```powershell
python src/train.py
python src/predict.py
python src/evaluate.py
```

Training starts from scratch and writes `model_<train_size>.pt` and `history_<train_size>.csv`. If matching weights are available, run the last two commands directly. `src/predict.py` prints eight examples, including when imported by `src/evaluate.py`. Evaluation writes `result_<train_size>.csv` in the root. Restore `train_limit: null` for the full experiment. The split and shuffle in `src/data.py` use `random_state=42`. Evaluation samples the 1,000 test pairs using `seed` from the configuration.

Run both checks for tensor shapes and loss computation.

```powershell
python src/test_model.py
python src/test_dataset.py
```

## Project layout

```text
config.yaml              Experiment settings (full train by default)
requirements.txt         Python dependencies
data/README.md            Corpus source, attribution and SHA-256
src/
  data.py                Corpus filtering, group split, vocabularies and encoding
  dataset.py             TranslationDataset and batch padding
  model.py               GRU encoder, decoder and Seq2Seq
  train.py               Training, validation and checkpoint selection
  predict.py             Greedy decoding and punctuation detokenization
  evaluate.py            Corpus BLEU and chrF on fixed sampled pairs
  test_model.py          Encoder shape check
  test_dataset.py        Dataset, model forward and loss check
reports/
  original/              Historical BLEU and chrF CSVs
  detokenized/           Reevaluated BLEU and chrF CSVs
  history/               Original train and validation loss by epoch
  training_times.csv     Recorded training durations
  figures/               Five PNG figures generated from CSVs
```

## Limitations and follow-up

- Word-level vocabularies map unseen words to `<UNK>`. Russian inflection fragments the vocabulary and rare forms receive fewer updates. Subword tokenization would give the model shared units for related forms.
- The decoder only receives the final encoder state, with no attention over source positions. This fixed-state bottleneck and the short-sentence training filter limit performance on longer inputs. An attention-based GRU would be a useful comparison in a future experiment.
- Greedy decoding commits to one token at a time. Beam search could test whether exploring more candidate sequences helps.
- The held-out sample covers one corpus, and group splitting uses exact source strings. Paraphrases and near-duplicates can remain across partitions. Multi-seed runs and an equal-update comparison would clarify how much of the gain comes from extra data versus extra update steps.

The release keeps the original training and model code. The publication checks record what was executed and the provenance of each result. [Verification](VERIFICATION.md)
