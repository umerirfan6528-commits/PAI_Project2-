# Movie Review Sentiment Classification

Enter a movie review to see its predicted sentiment and the probability of
each label. The Flask app uses the model included in this folder.

## Run the website

From the project folder in Windows PowerShell, use a compatible Python installation.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_local.py
~~~

Open [the review form](http://127.0.0.1:5000/). Press Ctrl+C to stop.
After setup, only the last command is needed. The demo does not require
Supabase credentials. You can also run test_model.py with the same interpreter.

## Results for the included model

The export used 2979 cleaned reviews. The training set had 2383 reviews.
On the held-out test set the classifier got **435 of 596** correct.
Accuracy was **72.99%** and macro F1 was **0.6566**.

| Sentiment | Precision | Recall | F1 | Reviews |
|---|---:|---:|---:|---:|
| Negative | 0.692 | 0.568 | 0.624 | 111 |
| Neutral | 0.579 | 0.452 | 0.508 | 146 |
| Positive | 0.783 | 0.903 | 0.838 | 339 |

[Saved model report](results/export.txt)

[Validation and baseline results](results/evaluation.txt)

![Confusion matrix](results/confusion_matrix.png)

## How the model works

The data loader removes duplicates and drops missing ratings and empty text.
It labels ratings of 4 or less negative, ratings of 7 or more positive and
the remaining ratings neutral. Ratings are imperfect labels, particularly
when a review mixes criticism and praise.

The API and training code share the text cleaner in api/preprocessor.py.
The saved TF-IDF vectorizer uses api/_review_features.py to normalize negation.
Keep both files with api/model.joblib. TF-IDF turns words and pairs of words
into numeric features. Logistic Regression assigns probabilities to the three
classes. Balanced class weights account for the uneven class sizes.

## Optional training

For authorized training access, copy file.env.example to file.env and fill in
the Supabase URL and key locally. The loader reads review_text and rating from
tmdb_reviews. Keep credentials out of version control.

~~~powershell

.\.venv\Scripts\python.exe train.py
~~~

1. Load the reviews once and make a stratified 80/20 split with seed 42.
2. Remove any text duplicates introduced by negation handling.
3. Use GridSearchCV and five stratified training folds to compare C values
   of 0.1, 1 and 10. TF-IDF learns its vocabulary inside each fold.
4. Select the highest mean macro F1 so each sentiment has equal weight.
5. Compare the selected model with a majority baseline on the held-out set.
6. Save the model, report and confusion matrix under training_runs in a new
   folder. The website continues to use the original tested export.

The original comparison selected Logistic Regression. This simpler training
script tunes that classifier only. A change in the live data or its row order
can change the split, selected settings and scores on future runs.

The optional collector_live.py utility imports new rated reviews into Supabase. It writes to the database and is separate from training and prediction.
