# Ticket Text Classification Report

## Dataset
- Total tickets: 900
- Unique ticket IDs: 900
- Categories: 6
- Training tickets: 720
- Testing tickets: 180
- Split: stratified 80/20, random_state=42

## Text preprocessing
- Lowercase normalization
- URL and Markdown link removal
- Regex punctuation and number removal
- English stopword removal
- Porter stemming

## Bag of Words
- Training matrix: (720, 173)
- Vocabulary size: 173

## TF-IDF
- Training matrix: (720, 173)
- Manual TF-IDF maximum absolute difference: 0.0000000000
- Manual implementation verification: PASSED

## TF-IDF + Logistic Regression
- Accuracy: 0.9500
- Macro precision: 0.9506
- Macro recall: 0.9500
- Macro F1: 0.9498

## MiniLM embeddings
- Model: sentence-transformers/all-MiniLM-L6-v2
- Embedding shape: (900, 384)
- Embedding dimensions: 384

## MiniLM + PyTorch MLP
- Hidden layers: 128 and 64
- Epochs: 100
- Accuracy: 0.9778
- Macro precision: 0.9783
- Macro recall: 0.9778
- Macro F1: 0.9779

## Error analysis
- TF-IDF incorrect predictions: 9
- MLP incorrect predictions: 4

## Model comparison

| model                        |   accuracy |   macro_precision |   macro_recall |   macro_f1 |
|:-----------------------------|-----------:|------------------:|---------------:|-----------:|
| TF-IDF + Logistic Regression |   0.95     |          0.950631 |       0.95     |   0.949787 |
| MiniLM + PyTorch MLP         |   0.977778 |          0.978315 |       0.977778 |   0.977866 |

## Artifacts
- `ticket_bow_vectorizer.joblib`
- `ticket_tfidf_model.joblib`
- `ticket_minilm_mlp.pt`
- `ticket_label_encoder.joblib`
- `ticket_embeddings.csv`
- `ticket_model_comparison.csv`
- `ticket_prediction_errors.csv`

## Limitations
The dataset is synthetic and evenly distributed across six categories.
Results on this dataset may not represent real-world ticket performance.
The test set is held out from model training.
