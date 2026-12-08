# Product Title Classification

A Chinese e-commerce product title classifier built by fine-tuning `bert-base-chinese`. It maps a product title to one of 30 categories and provides both a command-line interface and a FastAPI service.

## Highlights

- Fine-tuned `BertForSequenceClassification` on 88,824 labeled product titles.
- 30 categories, with `accuracy_score` and weighted `f1_score` for evaluation.
- Custom trainer with early stopping, AMP on CUDA, checkpoint resume, and TensorBoard logging.
- Single-title and batch prediction from the CLI or through `POST /title_classify`.
- Raw TSV data, tokenizer configuration, label mappings, and dependency pins are included.

## Repository layout

| Path | Description |
| --- | --- |
| `src/main.py` | CLI entry point: `process`, `train`, `predict`, `evaluate`, `service` |
| `src/configuration/config.py` | Path configuration for data, logs, models, and pretrained weights |
| `src/preprocess/process.py` | Loads TSV data, encodes labels, tokenizes titles, saves Arrow datasets |
| `src/preprocess/dataset.py` | Dataset and DataLoader helpers |
| `src/runner/train.py` | Model training, early stopping, checkpointing, metrics, TensorBoard |
| `src/runner/evaluate.py` | Evaluates the saved model on the test split |
| `src/runner/predict.py` | Single and batch inference |
| `src/web/app.py` | FastAPI application and prediction endpoint |
| `data/raw/` | Raw TSV files: `train.txt`, `valid.txt`, `test.txt` |
| `data/processed/` | Generated Arrow datasets (not committed) |
| `pretrained/bert-base-chinese/` | Local BERT tokenizer configuration and weights directory |
| `models/` | Fine-tuned model config, labels, weights, and checkpoints |
| `logs/` | TensorBoard event files (not committed) |

## Dataset

The raw files are tab-separated with two columns:

```text
label<TAB>text_a
```

| Split | Examples |
| --- | ---: |
| Train | 88,824 |
| Validation | 22,207 |
| Test | 22,207 |

There are 30 labels, including `3C数码`, `个护`, `家居`, `服饰内衣`, `美妆`, `书籍`, and others. The full list is in `models/labels.txt`.

## Environment

The project was developed with:

- Python 3.12
- torch 2.15.0+cu132
- transformers 5.24.1
- datasets 5.2.0
- scikit-learn 1.9.1
- fastapi 0.165.0
- uvicorn 0.54.0

Create an environment and install dependencies:

```bash
conda create -n product-classify python=3.12
conda activate product-classify
pip install -r requirements.txt
```

`requirements.txt` pins a CUDA 13.2 PyTorch wheel. If you need CPU-only PyTorch or a different CUDA version, install a matching PyTorch build first, then install the remaining packages.

## Preparing model files

Large binary files are intentionally excluded from this repository. To run the project, prepare the following locally:

1. Put the pretrained BERT weights at:

   ```text
   pretrained/bert-base-chinese/model.safetensors
   ```

   The tokenizer files (`config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`) are already included.

2. For evaluation, prediction, or API service, either:
   - run `python main.py train` to produce `models/model.safetensors`, or
   - place an existing fine-tuned `model.safetensors` in `models/`.

3. `models/config.json` and `models/labels.txt` are included. `models/checkpoint/checkpoint.pt` and `data/processed/` are generated locally and ignored by Git.

## Usage

Run all commands from the `src` directory:

```bash
cd src
```

### 1. Preprocess raw data

```bash
python main.py process
```

This writes the tokenized datasets to `data/processed/`.

### 2. Train

```bash
python main.py train
```

If `models/checkpoint/checkpoint.pt` exists, training resumes from it.

### 3. Evaluate on the test split

```bash
python main.py evaluate
```

Example output:

```text
{'loss': 0.2608, 'accuracy': 0.9243, 'f1': 0.9245}
```

### 4. Predict titles

```bash
python main.py predict --text "105克旺旺仙贝" "诺优能较大婴儿配方奶粉2段"
```

If `--text` is omitted, three built-in example titles are used.

### 5. Start the API service

```bash
python main.py service
```

The service listens on `http://127.0.0.1:8001` and exposes `POST /title_classify`.

Single title:

```bash
curl -X POST http://127.0.0.1:8001/title_classify \
  -H "Content-Type: application/json" \
  -d '{"name": "105克旺旺仙贝"}'
```

Batch titles:

```bash
curl -X POST http://127.0.0.1:8001/title_classify \
  -H "Content-Type: application/json" \
  -d '{"name": ["105克旺旺仙贝", "滋源无患子控油清爽护发素265ml"]}'
```

## Training configuration

The defaults in `src/runner/train.py` are:

| Parameter | Value |
| --- | --- |
| Epochs | 10 |
| Batch size | 16 |
| Learning rate | 5e-5 |
| Optimizer | Adam |
| Early stopping metric | Validation loss |
| Early stopping patience | 3 |
| Checkpoint / evaluation interval | 1000 steps |
| AMP | Enabled on CUDA |
| Random seed | 42 |

Validation data is not shuffled. Training and evaluation metrics are written to TensorBoard under `logs/`.

## Results

After continued training, the best checkpoint was reached at step 14,000 with a validation loss of 0.2608. Early stopping triggered at step 17,000.

| Metric | Test set result |
| --- | ---: |
| Accuracy | 92.43% |
| Weighted F1 | 92.45% |
| Loss | 0.2608 |

Correct predictions: approximately 20,527 out of 22,207 test examples.

## License

MIT License. See `LICENSE` for details.
