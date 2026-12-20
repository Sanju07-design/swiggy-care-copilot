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
- Training matrix: (720, 170)
- Testing matrix: (180, 170)
- Vocabulary size: 170
- Training matrix density: 3.859477%
- Training matrix sparsity: 96.140523%

BoW represents each document using token occurrence counts.

## 4. TF-IDF and manual verification

- Vectorizer: scikit-learn `TfidfVectorizer`.
- Training matrix: (720, 170)
- Testing matrix: (180, 170)
- Vocabulary size: 170
- Training matrix density: 3.859477%
- Training matrix sparsity: 96.140523%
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
- Accuracy from saved confusion matrix: 0.9556.

### Per-class metrics

| Category              |   Precision |   Recall |   F1-score |   Support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |      0.9333 |   0.9333 |     0.9333 |        30 |
| food_quality          |      1.0000 |   0.9667 |     0.9831 |        30 |
| late_delivery         |      0.9355 |   0.9667 |     0.9508 |        30 |
| payment_failure       |      0.9375 |   1.0000 |     0.9677 |        30 |
| refund_status         |      1.0000 |   0.9000 |     0.9474 |        30 |
| wrong_or_missing_item |      0.9355 |   0.9667 |     0.9508 |        30 |

### Confusion matrix

Rows represent actual categories; columns represent predicted categories.

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               28 |              0 |               1 |                 1 |               0 |                       0 |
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
- Optimizer: Adam.
- Learning rate: 0.001.
- Weight decay: 0.0001.
- Dropout: 0.25 and 0.15.
- Regularisation rationale: dropout and weight decay reduce overfitting on the small synthetic training split.
- Loss: CrossEntropyLoss applied to raw logits and integer class indices.
- Output: six ticket categories.
- Training epochs: 100.
- Accuracy from saved confusion matrix: 0.9778.

### Training loss at every 10 epochs

|   epoch |   training_loss |
|--------:|----------------:|
|      10 |        0.098847 |
|      20 |        0.035535 |
|      30 |        0.018609 |
|      40 |        0.012101 |
|      50 |        0.009778 |
|      60 |        0.011118 |
|      70 |        0.007389 |
|      80 |        0.003437 |
|      90 |        0.004652 |
|     100 |        0.003648 |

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
| TF-IDF + Logistic Regression |     0.9556 |            0.9570 |         0.9556 |     0.9555 |
| MiniLM + PyTorch MLP         |     0.9778 |            0.9783 |         0.9778 |     0.9779 |

### Macro-F1 and per-class F1 comparison

| Category | TF-IDF F1 | MiniLM + MLP F1 |
|---|---:|---:|
| Macro-F1 | 0.9555 | 0.9779 |
| app_or_account | 0.9333 | 0.9508 |
| food_quality | 0.9831 | 0.9831 |
| late_delivery | 0.9508 | 0.9831 |
| payment_failure | 0.9677 | 0.9836 |
| refund_status | 0.9474 | 0.9667 |
| wrong_or_missing_item | 0.9508 | 1.0000 |

| Measure | TF-IDF + Logistic Regression | MiniLM + MLP |
|---|---:|---:|
| Accuracy | 0.9556 | 0.9778 |
| Incorrect predictions | 8 | 4 |

## 9. Error analysis

- TF-IDF incorrect predictions: 8.
- MiniLM + MLP incorrect predictions: 4.
- Distinct tickets with at least one model error: 5.

The first five distinct tickets with at least one incorrect prediction are shown below. A ticket can contain more than one intent, while the classifier is trained to return one category. These overlapping intents can create classification ambiguity.

### Ticket T0514
- Actual category: `refund_status`
- TF-IDF prediction: `app_or_account`
- MiniLM + MLP prediction: `app_or_account`
- TF-IDF correct: False
- MLP correct: False
- Likely cause: A second distracting complaint introduces vocabulary from another category.
- Ticket text: cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice

### Ticket T0646
- Actual category: `food_quality`
- TF-IDF prediction: `food_quality`
- MiniLM + MLP prediction: `refund_status`
- TF-IDF correct: True
- MLP correct: False
- Likely cause: A second distracting complaint introduces vocabulary from another category.
- Ticket text: The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!

### Ticket T0091
- Actual category: `late_delivery`
- TF-IDF prediction: `app_or_account`
- MiniLM + MLP prediction: `app_or_account`
- TF-IDF correct: False
- MLP correct: False
- Likely cause: A second distracting complaint introduces vocabulary from another category.
- Ticket text: the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank

### Ticket T0756
- Actual category: `app_or_account`
- TF-IDF prediction: `payment_failure`
- MiniLM + MLP prediction: `payment_failure`
- TF-IDF correct: False
- MLP correct: False
- Likely cause: A second distracting complaint introduces vocabulary from another category.
- Ticket text: unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761

### Ticket T0596
- Actual category: `refund_status`
- TF-IDF prediction: `wrong_or_missing_item`
- MiniLM + MLP prediction: `refund_status`
- TF-IDF correct: False
- MLP correct: True
- Likely cause: A second distracting complaint introduces vocabulary from another category.
- Ticket text: Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!


## 10. Inference interface

`src/text_inference.py` loads the saved TF-IDF vectorizer and Logistic Regression model.

- `classify_ticket_details(ticket_text)` returns the predicted category, confidence and class probabilities.
- `classify_ticket(ticket_text)` returns a `(category, confidence)` tuple.
- Empty text and non-string inputs are rejected.

## 11. Saved artifacts

- `models/ticket_bow_vectorizer.joblib`
- `models/ticket_tfidf_model.joblib`
- `models/ticket_tfidf_v1.pkl`
- `models/ticket_minilm_mlp.pt`
- `models/ticket_mlp_v1.pt`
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


## 13. Assignment-defined manual TF-IDF

The required unsmoothed calculation uses TF = count(term in document) / total preprocessed terms in the document and IDF = log(N / DF(term)). For the selected training ticket, the term is 'refund'.

- N (training documents): 720
- TF numerator (term count): 1
- TF denominator (document terms): 3
- TF: 0.33333333
- DF (training documents containing the term): 102
- IDF = log(720 / 102): 1.95427840
- Manual TF-IDF result: 0.65142613

### Five highest-scoring terms for the selected ticket

| Term    |         TF |   DF |        IDF |     TF-IDF |
|:--------|-----------:|-----:|-----------:|-----------:|
| reflect | 0.33333333 |   20 | 3.58351894 | 1.19450631 |
| day     | 0.33333333 |   32 | 3.11351531 | 1.03783844 |
| refund  | 0.33333333 |  102 | 1.95427840 | 0.65142613 |

## 14. Five original tickets and cleaned text

| Ticket | Original text | clean_text output |
|---|---|---|
| T0545 | `I was promised a refund but nothing has come back to my account, very disappointed!!!` | `i was promised a refund but nothing has come back to my account very disappointed` |
| T0161 | `GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT` | `got paneer instead of chicken wrong item delivered this is urgent` |
| T0439 | `CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT` | `card was charged and the app says payment pending this is urgent` |
| T0261 | `incomplete order delivered, the raita is absent https://help.example.com/t/6474` | `incomplete order delivered the raita is absent` |
| T0033 | `order delayed by almost an hour, nobody is updating me, thanks` | `order delayed by almost an hour nobody is updating me thanks` |

## 15. Class balance

| category              |   ticket_count |
|:----------------------|---------------:|
| app_or_account        |            150 |
| food_quality          |            150 |
| late_delivery         |            150 |
| payment_failure       |            150 |
| refund_status         |            150 |
| wrong_or_missing_item |            150 |

## 16. Stemming versus lemmatization

Porter stemming was selected because it is fast and maps many inflected forms to a shared token, improving vocabulary overlap for care-routing. It is more aggressive than lemmatization and can produce non-dictionary stems.

| Corpus word | Porter stem | Lemmatized form (verb sense) |
|---|---|---|
| arrived | arriv | arrive |
| received | receiv | receive |
| delivered | deliv | deliver |

## 17. Training behaviour and routing choice

The MLP training loss is recorded every ten epochs and falls from 0.098847 at epoch 10 to 0.003648 at epoch 100, with small later fluctuations. Its held-out macro-F1 is 0.9779; the separate test result suggests useful generalisation on this synthetic split, but the loss curve alone cannot quantify a train-versus-test metric gap or rule out overfitting. The TF-IDF classifier is used for routing because its macro-F1 is 0.9555 already exceeds the 0.85 acceptance threshold and has a simpler, lighter inference path; the MiniLM model remains a comparison model.
