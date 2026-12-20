# Ticket Text Classification Report

## 1. Dataset and split

- Total tickets: 900
- Unique ticket IDs: 900
- Categories: 6
- Training tickets: 720
- Testing tickets: 180
- Split: stratified 80/20, random_state=42.
- Training and test data were separated before fitting the vectorizers and classifiers.

## 2. Text preprocessing

The implementation uses two reusable functions in `src/text_preprocessing.py`.

- Lowercase normalization.
- URL removal.
- Markdown link handling: retain the link text and remove its URL.
- Email-address removal.
- Punctuation, digits and non-alphabetic character removal.
- Whitespace normalization.
- English stopword removal during tokenization.
- Porter stemming.

The implementation uses Porter stemming; it does not claim to perform lemmatization.

## 3. Bag of Words

- Vectorizer: scikit-learn `CountVectorizer`.
- Training matrix: (720, 173)
- Testing matrix: (180, 173)
- Vocabulary size: 173
- Training matrix density: 3.937861%
- Training matrix sparsity: 96.062139%

BoW represents each document using token occurrence counts.

## 4. TF-IDF and manual verification

- Vectorizer: scikit-learn `TfidfVectorizer`.
- Training matrix: (720, 173)
- Testing matrix: (180, 173)
- Vocabulary size: 173
- Training matrix density: 3.937861%
- Training matrix sparsity: 96.062139%
- Manual TF-IDF maximum absolute difference on five training documents: 0.000000000000
- Verification result: PASSED (acceptance tolerance: 1e-6).

The calculation uses smoothed inverse document frequency:

`IDF(t) = log((1 + N) / (1 + DF(t))) + 1`

where N is the number of training documents and DF(t) is the number of training documents containing token t.

Term frequency is multiplied by IDF, followed by L2 normalization of each document vector.

### Example TF-IDF arithmetic

The following values are calculated from the first saved training document.

- Number of training documents (N): 720
- Document-vector L2 norm before normalization: 6.77752699

| Token   |   TF |   Document frequency |      IDF |   TF x IDF |   Normalized TF-IDF |
|:--------|-----:|---------------------:|---------:|-----------:|--------------------:|
| reflect |    1 |                   20 | 4.536117 |   4.536117 |            0.669288 |
| day     |    1 |                   32 | 4.084132 |   4.084132 |            0.602599 |
| refund  |    1 |                  102 | 2.945910 |   2.945910 |            0.434659 |

## 5. TF-IDF + Logistic Regression

- Classifier: Logistic Regression.
- Maximum iterations: 2000.
- Class weighting: balanced.
- Regularization parameter C: 5.0.
- Accuracy from saved confusion matrix: 0.9500.

### Per-class metrics

| Category              |   Precision |   Recall |   F1-score |   Support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |      0.9310 |   0.9000 |     0.9153 |        30 |
| food_quality          |      1.0000 |   0.9667 |     0.9831 |        30 |
| late_delivery         |      0.9355 |   0.9667 |     0.9508 |        30 |
| payment_failure       |      0.9375 |   1.0000 |     0.9677 |        30 |
| refund_status         |      0.9643 |   0.9000 |     0.9310 |        30 |
| wrong_or_missing_item |      0.9355 |   0.9667 |     0.9508 |        30 |

### Confusion matrix

Rows represent actual categories; columns represent predicted categories.

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               27 |              0 |               1 |                 1 |               1 |                       0 |
| food_quality          |                0 |             29 |               0 |                 0 |               0 |                       1 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 1 |              27 |                       1 |
| wrong_or_missing_item |                0 |              0 |               1 |                 0 |               0 |                      29 |

## 6. MiniLM sentence embeddings

- Model: `sentence-transformers/all-MiniLM-L6-v2`.
- Embedding dimensions: 384.
- Number of ticket embeddings: 900.
- Saved embedding file: `ticket_embeddings.csv`; 384 embedding columns.

## 7. MiniLM + PyTorch MLP

- Input dimensions: 384.
- Hidden layers: 128 and 64.
- Activation: ReLU.
- Dropout: 0.25 and 0.15.
- Output: six ticket categories.
- Training epochs: 100.
- Accuracy from saved confusion matrix: 0.9778.

### Training loss at every 10 epochs

|   epoch |   training_loss |
|--------:|----------------:|
|      10 |        0.110531 |
|      20 |        0.035207 |
|      30 |        0.016446 |
|      40 |        0.012532 |
|      50 |        0.007246 |
|      60 |        0.010058 |
|      70 |        0.004737 |
|      80 |        0.005647 |
|      90 |        0.003564 |
|     100 |        0.007032 |

### Per-class metrics

| Category              |   Precision |   Recall |   F1-score |   Support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |      0.9355 |   0.9667 |     0.9508 |        30 |
| food_quality          |      1.0000 |   0.9667 |     0.9831 |        30 |
| late_delivery         |      1.0000 |   0.9667 |     0.9831 |        30 |
| payment_failure       |      0.9677 |   1.0000 |     0.9836 |        30 |
| refund_status         |      0.9667 |   0.9667 |     0.9667 |        30 |
| wrong_or_missing_item |      1.0000 |   1.0000 |     1.0000 |        30 |

### Confusion matrix

Rows represent actual categories; columns represent predicted categories.

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               29 |              0 |               0 |                 1 |               0 |                       0 |
| food_quality          |                0 |             29 |               0 |                 0 |               1 |                       0 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 0 |              29 |                       0 |
| wrong_or_missing_item |                0 |              0 |               0 |                 0 |               0 |                      30 |

## 8. Model comparison

| model                        |   accuracy |   macro_precision |   macro_recall |   macro_f1 |
|:-----------------------------|-----------:|------------------:|---------------:|-----------:|
| TF-IDF + Logistic Regression |     0.9500 |            0.9506 |         0.9500 |     0.9498 |
| MiniLM + PyTorch MLP         |     0.9778 |            0.9783 |         0.9778 |     0.9779 |

| Measure | TF-IDF + Logistic Regression | MiniLM + MLP |
|---|---:|---:|
| Accuracy | 0.9500 | 0.9778 |
| Incorrect predictions | 9 | 4 |

## 9. Error analysis

- TF-IDF incorrect predictions: 9.
- MiniLM + MLP incorrect predictions: 4.
- Distinct tickets with at least one model error: 10.

The first five distinct tickets with at least one incorrect prediction are shown below. A ticket can contain more than one intent, while the classifier is trained to return one category. These overlapping intents can create classification ambiguity.

### Ticket T0861
- Actual category: `app_or_account`
- TF-IDF prediction: `refund_status`
- MiniLM + MLP prediction: `app_or_account`
- TF-IDF correct: False
- MLP correct: True
- Ticket text: CANNOT LOG IN, THE OTP NEVER ARRIVES ON MY PHONE, ALSO PLEASE SHARE THE REFUND REFERENCE, KINDLY RESOLVE order #ORD000263

### Ticket T0596
- Actual category: `refund_status`
- TF-IDF prediction: `wrong_or_missing_item`
- MiniLM + MLP prediction: `refund_status`
- TF-IDF correct: False
- MLP correct: True
- Ticket text: Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!

### Ticket T0547
- Actual category: `refund_status`
- TF-IDF prediction: `payment_failure`
- MiniLM + MLP prediction: `refund_status`
- TF-IDF correct: False
- MLP correct: True
- Ticket text: refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks

### Ticket T0514
- Actual category: `refund_status`
- TF-IDF prediction: `app_or_account`
- MiniLM + MLP prediction: `app_or_account`
- TF-IDF correct: False
- MLP correct: False
- Ticket text: cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice

### Ticket T0177
- Actual category: `wrong_or_missing_item`
- TF-IDF prediction: `late_delivery`
- MiniLM + MLP prediction: `wrong_or_missing_item`
- TF-IDF correct: False
- MLP correct: True
- Ticket text: MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice


## 10. Inference interface

`src/text_inference.py` loads the saved TF-IDF vectorizer and Logistic Regression model.

- `classify_ticket_details(ticket_text)` returns the predicted category, confidence and class probabilities.
- `classify_ticket(ticket_text)` returns a `(category, confidence)` tuple.
- Empty text and non-string inputs are rejected.

## 11. Saved artifacts

- `models/ticket_bow_vectorizer.joblib`
- `models/ticket_tfidf_model.joblib`
- `models/ticket_minilm_mlp.pt`
- `models/ticket_label_encoder.joblib`
- `data/processed/ticket_embeddings.csv`
- `data/processed/ticket_model_comparison.csv`
- `data/processed/ticket_prediction_errors.csv`
- `data/processed/ticket_tfidf_confusion_matrix.csv`
- `data/processed/ticket_mlp_confusion_matrix.csv`
- `data/processed/mlp_training_history.csv`
- `data/processed/tickets_train.csv`
- `data/processed/tickets_test.csv`

## 12. Limitations

- The dataset is synthetic and evenly distributed across six categories.
- Results may not represent real-world customer-support ticket performance.
- Tickets containing multiple issues are assigned one target category.
- The test set is held out from classifier fitting.
- Report statistics are calculated from the saved training, test and evaluation artifacts; this report-building step does not retrain either classifier.
