import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,classification_report
import joblib
df=pd.read_csv("spam.csv",encoding='latin-1')
df.columns=['label','message']
print(df.head())
df['label']=df['label'].map({'ham':0,'spam':1})
#collects unique words
vectorizer=TfidfVectorizer(stop_words='english')
x=vectorizer.fit_transform(df['message'])
y=df['label']
#split data
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
#probablity(naive)
model =MultinomialNB()
model.fit(x_train,y_train)
#how good my model working
y_pred=model.predict(x_test)
print("Accuracy:",accuracy_score(y_test,y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test,y_pred))
#checking
sample_email = ["Congratulations! You won a free ticket"]
sample_vector = vectorizer.transform(sample_email)
prediction = model.predict(sample_vector)
if prediction[0] == 1:
    print("Spam Email")
else:
    print("Not Spam")
#saving model
joblib.dump(model,"spam_model.pkl")
joblib.dump(vectorizer,"vectorizer.pkl")    
