
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def run(X,y):
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42)
    m = LogisticRegression(max_iter=200)
    m.fit(Xtr,ytr)
    p = m.predict(Xte)
    return accuracy_score(yte,p), m
