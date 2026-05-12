import pandas as pd
import re
import pickle
from nltk.corpus import stopwords
from nltk import download
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
download('stopwords')
fake_df = pd.read_csv('dataset/Fake.csv')
true_df = pd.read_csv('dataset/True.csv')
fake_df['label'] = 0
true_df['label'] = 1
df = pd.concat([fake_df, true_df], axis=0)
df = df[['title', 'text', 'label']]
df['content'] = df['title'] + ' ' + df['text']
df['text']
df = df.dropna()
stop_words = set(stopwords.words('english'))
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]',' ',text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)
df['content'] = df['content'].apply(clean_text)
X = df['content']
Y = df['label']
vectorizer = TfidfVectorizer(max_features = 5000)
X = vectorizer.fit_transform(X)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 42)
model = LogisticRegression()
model.fit(X_train, Y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(Y_test, predictions)
print(f'Accuracy: {accuracy * 100:.2f}%')
print('Classification Report:')
print(classification_report(Y_test, predictions))
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))
print('Model and Vectorizer saved successfully!')



