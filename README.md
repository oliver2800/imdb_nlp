# Movie Review Sentiment Analysis (IMDB 50K)

## Overview
Binary sentiment classification (positive/negative) on the IMDB 50K movie review
dataset. Two approaches are implemented and compared:

1. **Baseline**: TF-IDF + Logistic Regression / Linear SVM
2. **Deep Learning**: Bidirectional LSTM on tokenized/padded sequences

## Dataset
- Source: [IMDB Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- 50,000 reviews, balanced 25,000 positive / 25,000 negative
- Download `IMDB Dataset.csv` and place it in `data/`

## Setup
```bash
pip install -r requirements.txt
```

## Usage
Run in this order:
```bash
cd src
python preprocess.py       # sanity check the cleaning pipeline
python baseline_model.py   # trains TF-IDF + Logistic Regression
python lstm_model.py       # trains Bidirectional LSTM (use Colab GPU for speed)
```

## Project Structure
```
imdb_nlp/
├── data/                  # place IMDB Dataset.csv here (not committed)
├── src/
│   ├── preprocess.py      # text cleaning + train/test split
│   ├── baseline_model.py  # TF-IDF + Logistic Regression / SVM
│   └── lstm_model.py      # Bidirectional LSTM
├── report/                 # final Word/PDF report
├── requirements.txt
└── README.md
```

## Results
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | _fill after running_ | | | |
| Bidirectional LSTM | _fill after running_ | | | |

## Notes
- Recommended: run `lstm_model.py` on Google Colab with GPU runtime enabled
  (Runtime → Change runtime type → GPU) — training on CPU is slow.
- Data is not included in this repo; download it fresh from Kaggle per the link above.
