import re
import torch
import random
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from datasets import load_dataset, concatenate_datasets
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix

'''
Data clean-up of trumps dataset. 

Below steps are performed for data clean-up:
1. Remove all the re-tweets and keep only the tweets by trump
2. Remove urls in the tweets
3. Convert all mentions in the tweets to a generic user
4. Remove hashtags from tweets.
5. Remove duplicate tweets
'''
# Get trump dataset
trump_dataset = load_dataset("fschlatt/trump-tweets")
trump_dataset = trump_dataset["train"]

# Data exploration
print(trump_dataset[0])
print(np.unique(trump_dataset["device"]))
print(len(trump_dataset["is_retweet"]))
print(len(trump_dataset[trump_dataset["is_retweet"]]))

# Remove all the re-tweets and keep only the tweets by trump
trump_dataset = trump_dataset.filter(lambda row: not row["is_retweet"])
print(len(trump_dataset))

# Remove urls in the tweets
def remove_urls(row):
    row["text"] = re.sub(r'https?://\S+|www\.\S+', 'HTTPURL', row["text"], flags=re.MULTILINE)
    return row

trump_dataset = trump_dataset.map(remove_urls)

# Convert all mentions in the tweets to a generic user, because we want to actually learn his writing style
def put_placeholder_mention(row):
    row["text"] = re.sub(r'@\S+', r'@USER', row["text"], re.MULTILINE)
    return row

trump_dataset = trump_dataset.map(put_placeholder_mention)

# Remove hashtags from tweets
# It might be too easy for the model to classify trump or not trump if it has hashtags like #AmericaFirst.
# We want the model to actually learn the writing style of trump.
def remove_hashtags(row):
    row["text"] = re.sub(r'#\S+', '', row["text"], re.MULTILINE)
    return row

trump_dataset = trump_dataset.map(remove_hashtags)

# Remove duplicate tweets
def deduplicate_tweets(dataset):
    seen_tweets = set()

    def remove_duplicates(row):
        if row["text"] not in seen_tweets:
            seen_tweets.add(row["text"])
            return row

    dataset = dataset.filter(remove_duplicates)
    return dataset
    
trump_dataset = deduplicate_tweets(trump_dataset)
print(len(trump_dataset))


'''
Data clean-up of non-trumps (other politicians) dataset.

Below steps are performed for data clean-up:
1. Remove urls in the tweets
2. Convert all mentions in the tweets to a generic user
3. Remove hashtags from tweets.
4. Remove tweets by trump in the political dataset
5. Remove duplicate tweets
'''

political_dataset = load_dataset("Jacobvs/PoliticalTweets")
political_dataset = political_dataset["train"]

# Perform same cleaning up for the text as done for trumps tweets
political_dataset = political_dataset.map(remove_urls)
political_dataset = political_dataset.map(put_placeholder_mention)
political_dataset = political_dataset.map(remove_hashtags)
political_dataset = political_dataset.filter(lambda row: "realDonaldTrump" not in row["username"])
political_dataset = deduplicate_tweets(political_dataset)
print(len(political_dataset))


'''
Merge trump and non-trump datasets and create a new dataset for classification.

Below steps are performed for creating the new dataset:
1. Remove the common rows between the trump and political dataset.
2. Randomly select rows from the political dataset to match the number of rows in the trump dataset
3. Get only relevant column - tweets column and add label
4. Combine the trump and political dataset
5. De-duplicate the combined dataset
'''
                            
print(f"The length of the trump dataset: ", len(trump_dataset))
print(f"The length of the political dataset: ", len(political_dataset))

# Remove the common rows between the trump and political dataset 
# We want to make sure that the model is not learning the same tweets from both datasets.
common_rows = set(trump_dataset["text"]) & set(political_dataset["text"])

trump_dataset = trump_dataset.filter(lambda x: x["text"] not in common_rows)
political_dataset = political_dataset.filter(lambda x: x["text"] not in common_rows)

print(len(trump_dataset))
print(len(political_dataset))

print(len(set(trump_dataset["text"]) & set(political_dataset["text"])))

# Randomly select rows from the political dataset to match the number of rows in the trump dataset
random.seed(42)
random_row_indices = random.sample(range(len(political_dataset)), k=len(trump_dataset))
filtered_political_dataset = political_dataset.select(random_row_indices)
print(len(filtered_political_dataset))

# Get only relevant column - tweets column and add label
# Trump will get label 1 and other political individuals will get 0
trump_dataset = trump_dataset.select_columns("text")
trump_dataset = trump_dataset.add_column(name="label", column=[1]*len(trump_dataset))

filtered_political_dataset = filtered_political_dataset.select_columns("text")
filtered_political_dataset = filtered_political_dataset.add_column(name="label", column=[0]*len(filtered_political_dataset))

print(trump_dataset)
print(filtered_political_dataset)

# Combine the trump and political dataset
dataset = concatenate_datasets([trump_dataset, filtered_political_dataset])
print(len(dataset))

# De-duplicate the combined dataset
dataset = deduplicate_tweets(dataset)


'''
TF-IDF and train-test split for classification model.

Below steps are performed:
1. Split the dataset into train and test sets
2. TF-IDF vectorization
3. Fit the vectorizer on the training data and transform both train and test data
'''

# Split the dataset into train and test sets
tweets = dataset["text"]
labels =  dataset["label"]

train_tweets, test_tweets, y_train, y_test = train_test_split(
    tweets,
    labels,
    test_size=0.2,
    random_state=42,
)

# Check for identical texts across classes
trump_texts = set(trump_dataset["text"])
political_texts = set(filtered_political_dataset["text"])

print("Overlap between classes:", len(trump_texts & political_texts))

# Check for identical texts across splits
print("Train/test text overlap:", len(set(train_tweets) & set(test_tweets)))

# Check for duplicates within each split
print("Training duplicates:", len(train_tweets) - len(set(train_tweets)))
print("Test duplicates:", len(test_tweets) - len(set(test_tweets)))

# TF-IDF vectorization
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
)

# Fit the vectorizer on the training data and transform both train and test data
X_train = vectorizer.fit_transform(train_tweets)
X_test = vectorizer.transform(test_tweets)

print("TF-IDF train shape:", X_train.shape)
print("TF-IDF test shape:", X_test.shape)
print("Sample vocabulary terms:", vectorizer.get_feature_names_out()[:10])


'''
Train and test a logistic regression model for classification.

Below steps are performed:
1. Train a logistic regression model on the training data
2. Evaluate the model on the test data
3. Check top words pushing toward each class
4. Test the model on a new tweet
5. Print the prediction and confidence for the new tweet
'''
model = LogisticRegression(
    C=1.0,
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Check top words pushing toward each class
feature_names = np.array(vectorizer.get_feature_names_out())
weights = model.coef_[0]

print("Positive class (Trump):")
print("Top 15 terms for", model.classes_[1], ":", feature_names[np.argsort(weights)[-15:][::-1]])

print("\nNegative class (Not trump):")
print("Top 15 terms for", model.classes_[0], ":", feature_names[np.argsort(weights)[:15]])

# Test the model on a new tweet
new_tweets = [test_tweets[0]]
actual_labels = [y_test[0]]

new_tweets_tfidf = vectorizer.transform(new_tweets)

predictions = model.predict(new_tweets_tfidf)
probabilities = model.predict_proba(new_tweets_tfidf)

for tweet, pred, probs, actual_label in zip(new_tweets, predictions, probabilities, actual_labels):
  confidence = max(probs) * 100
  print(f"Tweet: {tweet}")
  print(f"Prediction: {pred} ({confidence:.1f}% confidence)")
  print(f"Actual label: {actual_label}")