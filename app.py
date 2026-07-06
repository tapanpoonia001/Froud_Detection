from flask import Flask, request, render_template
import os
import pickle,numpy as np
app=Flask(__name__,template_folder="Templates",static_folder="Static")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model", "fraud.pkl")   
with open(model_path, 'rb') as f:
    model = pickle.load(f)
with open(os.path.join(BASE_DIR, "model", "scaler.pkl"), 'rb') as f:
    scaler = pickle.load(f)


@app.route('/')
def hello():
    return render_template('index.html')

@app.route('/row', methods=['POST'])
def row():
    v1=float(request.form['v1'])
    v2=float(request.form['v2'])
    v3=float(request.form['v3'])
    v4=float(request.form['v4'])
    v5=float(request.form['v5'])
    v6=float(request.form['v6'])
    v7=float(request.form['v7'])
    v8=float(request.form['v8'])
    v9=float(request.form['v9'])
    v10=float(request.form['v10'])
    v11=float(request.form['v11'])
    v12=float(request.form['v12'])
    v13=float(request.form['v13'])
    v14=float(request.form['v14'])
    v15=float(request.form['v15'])
    v16=float(request.form['v16'])
    v17=float(request.form['v17'])
    v18=float(request.form['v18'])
    v19=float(request.form['v19'])
    v20=float(request.form['v20'])
    v21=float(request.form['v21'])
    v22=float(request.form['v22'])
    v23=float(request.form['v23'])
    v24=float(request.form['v24'])
    v25=float(request.form['v25'])
    v26=float(request.form['v26'])
    v27=float(request.form['v27'])
    v28=float(request.form['v28'])
    amount=float(request.form['amount'])
    
    input_data = np.array([[v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, amount]])
    input_data_scaled = scaler.transform(input_data)
    prediction = model.predict(input_data_scaled)
    
if __name__ == '__main__':
    app.run(debug=True)