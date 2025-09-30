from flask import Flask,request,jsonify,render_template
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler 

application=Flask(__name__)
app=application

## Simple route to test the application
ridge_model=pickle.load(open('models/ridge.pkl','rb'))
Standard_Scaler=pickle.load(open('models/sclaer.pkl','rb'))


@app.route('/')
def index():
    return render_template('index.html')  

@app.route('/predict',methods=['GET','POST'])
def predict_datapoints():
    if request.method == 'POST':
        # Use get to avoid KeyError / BadRequest when fields are missing
        try:
            Temperature = request.form.get('Temperature', type=float)
            RH = request.form.get('RH', type=float)
            Ws = request.form.get('Ws', type=float)
            Rain = request.form.get('Rain', type=float)
            FFMC = request.form.get('FFMC', type=float)
            DMC = request.form.get('DMC', type=float)
            DC = request.form.get('DC', type=float)
            ISI = request.form.get('ISI', type=float)
            BUI = request.form.get('BUI', type=float)
        except Exception:
            return render_template('home.html', results=None, error='Invalid input types'), 400

        # Check for any missing values
        required = [Temperature, RH, Ws, Rain, FFMC, DMC, DC, ISI, BUI]
        if any(v is None for v in required):
            return render_template('home.html', results=None, error='Missing form fields'), 400

        # Prepare features in the order expected by the scaler/model
        features = np.array([[Temperature, RH, Ws, Rain, FFMC, DMC, DC, ISI, BUI]])
        try:
            scaled = Standard_Scaler.transform(features)
            prediction = ridge_model.predict(scaled)
            result = float(prediction[0])
        except Exception as e:
            return render_template('home.html', results=None, error=f'Prediction error: {e}'), 500

        return render_template('home.html', results=result)

    else:
        return render_template('home.html')

if __name__ == '__main__':
    application.run(host='0.0.0.0')
