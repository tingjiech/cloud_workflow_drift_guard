
from sklearn.metrics import classification_report

def evaluate(model,X,y):
    pred = model.predict(X)
    return classification_report(y,pred)
