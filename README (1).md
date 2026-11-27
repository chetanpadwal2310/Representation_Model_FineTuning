# Representation Models vs Fine-Tuning: DistilBERT on AG News

Does fine-tuning a pre-trained transformer really beat classical ML on top of frozen embeddings? This project answers that on the **AG News** 4-class topic classification task, using **DistilBERT** in two ways:

1. **Representation (feature extraction):** freeze DistilBERT, take the 768-d `[CLS]` embedding, and train classical ML models on it.
2. **Fine-tuning:** train DistilBERT end-to-end with a classification head.

> **Result:** the best classical model (Logistic Regression) reaches **91.1%** test accuracy. Fine-tuned DistilBERT reaches **94.0%**, which is about **31% fewer errors**.

---

## Dataset

[`fancyzhx/ag_news`](https://huggingface.co/datasets/fancyzhx/ag_news) from Hugging Face.

| Split | Samples | Notes |
|-------|---------|-------|
| Train | 120,000 | 30,000 per class |
| Test  | 7,600   | 1,900 per class (balanced) |

Classes: `World`, `Sports`, `Business`, `Sci/Tech`.
For fine-tuning, 10% of the training set is held out (stratified) as a validation split.

---

## Approach

```
                ┌──────────────────────────────────────────────┐
 Approach 1     │ Text → Tokenizer → frozen DistilBERT → [CLS] │ → LogReg / SVM / RF / XGBoost
 (Representation)└──────────────────────────────────────────────┘

                ┌──────────────────────────────────────────────┐
 Approach 2     │ Text → Tokenizer → DistilBERT + class. head  │ → trained end-to-end (Trainer)
 (Fine-tuning)  └──────────────────────────────────────────────┘
```

**Tokenization:** `distilbert-base-uncased` WordPiece tokenizer (30,522 vocab), lower-cased, `[CLS]`/`[SEP]` added, truncated to 128 tokens.

**Fine-tuning setup**

| Setting | Value |
|---------|-------|
| Base model | `distilbert-base-uncased` (6 layers, 768 hidden) |
| Head | `AutoModelForSequenceClassification`, 4 labels |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Batch size | 32 |
| Weight decay | 0.01 |
| Max length | 128 |
| Model selection | best checkpoint on validation split |
| Training time | ~59 min on a Colab GPU (10,125 steps) |

---

## Results

### 1. Classical models on frozen embeddings (test set)

| Model | Accuracy | Macro F1 | Train Acc. | Remark |
|-------|:--------:|:--------:|:----------:|--------|
| **Logistic Regression** | **0.9113** | **0.9113** | 0.92 | Best, small train-test gap |
| Linear SVM | ~0.91 | 0.91 | 0.92 | Essentially tied |
| XGBoost | 0.8967 | 0.8967 | 0.92 | Lower accuracy |
| Random Forest | 0.8941 | 0.8939 | 1.00 | Overfits (100% train) |

Logistic Regression is stable across regularisation strengths: test accuracy ranges from 0.9029 to 0.9113 for C between 0.01 and 100.

### 2. Best classical model vs fine-tuned DistilBERT (test set)

| Metric | Logistic Regression | Fine-tuned DistilBERT | Change |
|--------|:------------------:|:---------------------:|:------:|
| Accuracy | 0.9113 | **0.9401** | +2.88 pts |
| Precision | 0.9113 | **0.9402** | +2.9 pts |
| Recall | 0.9113 | **0.9401** | +2.9 pts |
| F1-score | 0.9113 | **0.9401** | +2.88 pts |
| Misclassified (of 7,600) | 674 | **465** | -31% |
| Business / Sci-Tech confusions | 323 | **241** | -25% |

(Fine-tuned model: eval loss 0.1725. Precision is the weighted average; classes are balanced, so it matches macro.)

### 3. Per-class F1

| Class | Logistic Regression | Fine-tuned DistilBERT |
|-------|:------------------:|:---------------------:|
| World | 0.91 | **0.95** |
| Sports | 0.98 | 0.98 |
| Business | 0.87 | **0.91** |
| Sci/Tech | 0.88 | **0.91** |

---

## Why fine-tuning helps

- **Task-specific representations:** with frozen embeddings, a classifier can only draw a boundary on generic features. Fine-tuning backpropagates through all 6 transformer layers, so attention and feed-forward weights adapt to news-topic cues.
- **Context-aware attention** helps on overlapping topics such as Business vs Sci/Tech.
- **Joint training:** the new classification head and the encoder are optimised together.
- **Gentle regularised training** (small learning rate, weight decay, few epochs, best-checkpoint selection) adapts the model without forgetting pre-trained knowledge.

**Trade-off:** fine-tuning takes about an hour on a GPU, whereas Logistic Regression fits in seconds on pre-computed embeddings. Roughly 3 points of accuracy is the price/benefit to weigh.

---

## Repository structure

```
Representation_Model_FineTuning/
├── notebooks/            # Experiment notebook(s)
├── src/
│   ├── model.py          # load_pretrained_model()
│   ├── preprocessing.py  # tokenize_function()
│   ├── feature_extraction.py  # extract_embeddings()
│   └── data_loader.ipynb
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Getting started

```bash
git clone https://github.com/chetanpadwal2310/Representation_Model_FineTuning.git
cd Representation_Model_FineTuning

pip install -r requirements.txt
pip install xgboost          # used for the XGBoost experiment
pip install -e .
```

Then open the notebook in `notebooks/` (a GPU runtime such as Google Colab is recommended, especially for fine-tuning) and run the cells in order.

**Requirements:** Python 3.10+, `torch`, `transformers`, `datasets`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `accelerate`, `xgboost`.

---

## Notes and limitations

- The Logistic Regression `C` sweep was compared on the test set, which is slightly optimistic. A validation split would be cleaner.
- The fine-tuned model trained on 108k samples (90% split) versus 120k for the classical models, so the comparison is, if anything, conservative.
- Fine-tuning pads every example to 128 tokens; dynamic padding alone would speed up training.
- Results come from a single run with one seed; no confidence intervals are reported.

## Possible next steps

- Try larger models (BERT-base, RoBERTa) or LoRA / parameter-efficient fine-tuning.
- Add dynamic padding and mixed precision to cut training time.
- Report results over multiple seeds.
- Add a small inference script or demo for predicting a headline's topic.

---

## Acknowledgements

- [Hugging Face Transformers](https://github.com/huggingface/transformers) and [Datasets](https://github.com/huggingface/datasets)
- DistilBERT: Sanh et al., *DistilBERT, a distilled version of BERT* (2019)
- AG News dataset: Zhang, Zhao & LeCun, *Character-level Convolutional Networks for Text Classification* (2015)
