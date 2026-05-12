import streamlit as st
import pickle
import re
import mysql.connector
from nltk.corpus import stopwords
from nltk import download
download('stopwords')
stop_words = set(stopwords.words('english'))
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
conn = mysql.connector.connect(
    host = 'localhost',
    user = 'root',
    password = 'Yaklamiza123',
    database = 'fake_news_project'
)
cursor = conn.cursor()
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)
st.set_page_config(page_title='Fake News Detection', page_icon='🤖')
st.title('Fake News Detection System')
st.write('Enter a news headline or article below and click predict.')
news_input = st.text_area('Enter News Text')
if st.button('Predict'):
    if news_input.strip() == '':
        st.warning('Please enter some news text.')
    else:
        cleaned = clean_text(news_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        probability = model.predict_proba(vectorized)[0]
        confidence = round(max(probability) * 100, 2)
        result = ''
        if prediction == 0:
            result = 'Fake News'
            st.error(f'Prediction:{result}')
        else:
            result = 'Real News'
            st.success(f'Prediction:{result}')
            st.info(f'Confidence: {confidence}%')
        query = """
        INSERT INTO prediction_history(news_text, prediction, confidence)
        VALUES(%s, %s, %s)
        """
        cursor.execute(query, (news_input, result, confidence))
        conn.commit()
st.success('Prediction saved to database successfully!')
st.subheader('Prediction History')
cursor.execute(
"""
SELECT prediction, confidence, checked_at
FROM prediction_history
ORDER BY id DESC
LIMIT 10
"""
)
rows = cursor.fetchall()
if rows:
    for row in rows:
        st.write(f"{row[2]} | {row[1]}% confidence")
else:
    st.write('No Predictions yet.')
                 
