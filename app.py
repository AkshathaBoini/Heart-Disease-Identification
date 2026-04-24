from flask import Flask,request,jsonify
from flask_cors import CORS
import pickle
import numpy as np

app=Flask(__name__)
CORS(app)

#load the saved model
with open('model.pkl','rb') as f:
    model=pickle.load(f)

@app.route('/')
def home():
    return "Heart Disease Identification Api Running!!!!!"

@app.route('/predict',methods=['POST'])
def predict():
    data=request.json

    features=[data['age'],
        data['sex'],
        data['cp'],
        data['trestbps'],
        data['chol'],
        data['fbs'],
        data['restecg'],
        data['thalach'],
        data['exang'],
        data['oldpeak'],
        data['slope'],
        data['ca'],
        data['thal']
        ]
    
    prediction=model.predict([features])[0]
    probability=model.predict_proba([features])[0][1]

    return jsonify({'prediction':int(prediction),
    'risk':'High Risk' if prediction==1 else 'Low Risk',
    'probability':round(float(probability)*100,2)
    })

if __name__=='__main__':
    app.run(debug=True)

