
from src.data_generator import generate
from src.baseline import run as base_run
from src.model import run as model_run

if __name__=="__main__":
    df = generate()
    X = df.drop("label",axis=1)
    y = df["label"]

    a1,_ = base_run(X,y)
    a2,_ = model_run(X,y)

    print("baseline",a1)
    print("improved",a2)
