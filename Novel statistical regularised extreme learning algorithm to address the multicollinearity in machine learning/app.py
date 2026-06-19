import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

from flask import Flask, render_template, request

import plotly
import plotly.express as px
import json

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

from sklearn.metrics import r2_score, mean_squared_error

from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

app = Flask(__name__)

def load_dataset(name):

    if name == "boston":
        data = fetch_openml(name="boston", as_frame=True)
        df = pd.concat([data.data, data.target], axis=1)

    elif name == "auto_price":
        data = fetch_openml(name="autos", as_frame=True)
        df = data.frame

    elif name == "forest":
        data = fetch_openml(name="forest_fires", as_frame=True)
        df = data.frame

    elif name == "machine_cpu":
        data = fetch_openml(name="cpu_small", as_frame=True)
        df = pd.concat([data.data, data.target], axis=1)

    elif name == "slump":
        url="https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/slump/slump_test.data"
        df=pd.read_csv(url)

    elif name == "fish":
        df=pd.read_csv("archive/Fish.csv")

    return df


def preprocess(df):

    # Replace missing symbols
    df.replace("?", np.nan, inplace=True)

    # Remove missing values
    df.dropna(inplace=True)

    # Reset index
    df.reset_index(drop=True, inplace=True)

    # Encode categorical columns
    le = LabelEncoder()

    for col in df.columns:

        # convert column to string first
        if df[col].dtype == "object" or df[col].dtype == "category":

            df[col] = df[col].astype(str)

            df[col] = le.fit_transform(df[col])

    # ensure all values numeric
    df = df.apply(pd.to_numeric)

    # target column (last column)
    target = df.columns[-1]

    X = df.drop(target, axis=1)
    y = df[target]

    # scaling
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test, df


class ELMRegressor:

    def __init__(self, hidden_nodes=100):

        self.hidden_nodes=hidden_nodes

    def fit(self,X,y):

        self.input_weights=np.random.randn(X.shape[1],self.hidden_nodes)
        self.bias=np.random.randn(self.hidden_nodes)

        H=np.tanh(np.dot(X,self.input_weights)+self.bias)

        self.beta=np.linalg.pinv(H).dot(y)

    def predict(self,X):

        H=np.tanh(np.dot(X,self.input_weights)+self.bias)

        return H.dot(self.beta)
    

class RidgeELM:

    def __init__(self, hidden_nodes=100, alpha=1):

        self.hidden_nodes=hidden_nodes
        self.alpha=alpha

    def fit(self,X,y):

        self.input_weights=np.random.randn(X.shape[1],self.hidden_nodes)
        self.bias=np.random.randn(self.hidden_nodes)

        H=np.tanh(np.dot(X,self.input_weights)+self.bias)

        I=np.identity(H.shape[1])

        self.beta=np.linalg.inv(H.T@H+self.alpha*I)@H.T@y

    def predict(self,X):

        H=np.tanh(np.dot(X,self.input_weights)+self.bias)

        return H.dot(self.beta)
    

def train_models(X_train,y_train):

    models={}

    models["XGBoost"]=XGBRegressor(n_estimators=500)
    models["LightGBM"]=LGBMRegressor(n_estimators=500)
    models["CatBoost"]=CatBoostRegressor(iterations=500,verbose=0)
    models["GradientBoost"]=GradientBoostingRegressor()

    models["ELM"]=ELMRegressor()
    models["RidgeELM"]=RidgeELM()

    for name,model in models.items():

        model.fit(X_train,y_train)

    return models

def correlation_plot(df):

    fig=px.imshow(df.corr(),
    color_continuous_scale="RdBu")

    return json.dumps(fig,cls=plotly.utils.PlotlyJSONEncoder)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/result",methods=["POST"])
def result():

    dataset=request.form["dataset"]

    df=load_dataset(dataset)

    X_train,X_test,y_train,y_test,df=preprocess(df)

    models=train_models(X_train,y_train)

    scores={}
    predictions={}

    for name,model in models.items():

        pred=model.predict(X_test)

        r2=r2_score(y_test,pred)

        scores[name]=r2

        predictions[name]=pred

    best_model=max(scores,key=scores.get)

    best_pred=predictions[best_model]

    corr=correlation_plot(df)

    fig=px.scatter(x=y_test,y=best_pred,title="Actual vs Predicted")
    pred_plot=json.dumps(fig,cls=plotly.utils.PlotlyJSONEncoder)

    fig=px.histogram(best_pred-y_test,title="Error Distribution")
    err_plot=json.dumps(fig,cls=plotly.utils.PlotlyJSONEncoder)

    fig=px.bar(x=list(scores.keys()),y=list(scores.values()),
    title="Model Comparison R2")
    model_plot=json.dumps(fig,cls=plotly.utils.PlotlyJSONEncoder)

    stats=df.describe().to_html()

    return render_template("result.html",
                           corr=corr,
                           pred=pred_plot,
                           err=err_plot,
                           model=model_plot,
                           stats=stats,
                           best_model=best_model)


if __name__=="__main__":
    app.run()