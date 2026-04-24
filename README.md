# Heart Disease Identification❤️
## Accuracy
🏆 98.54% accuracy achieved using Random Forest on UCI Heart Disease Dataset

A full stack web application that predicts heart disease risk 
using Machine Learning.

## What It Does
User enters 13 health metrics and the app instantly predicts 
whether they are at High Risk or Low Risk of heart disease, 
along with a probability percentage.

## ML Models Trained
- Random Forest Classifier — 98.54% accuracy ✅
- Gradient Boosting Classifier — 93.17% accuracy
- Selected Model: Random Forest (best performance)

## Dataset
- UCI Heart Disease Dataset
- 1025 patient records
- 14 health features

## Tech Stack
- Python
- Scikit-learn (Random Forest, Gradient Boosting)
- Pandas & NumPy
- Flask REST API
- Flask-CORS
- HTML, CSS, JavaScript

## How It Works
1. User enters health details in web form
2. JavaScript sends POST request to Flask API
3. Flask loads trained ML model
4. Model returns prediction and probability
5. Result displayed as High Risk or Low Risk

## How To Run Locally
1. Clone the repository
2. Install dependencies: pip install -r requirements.txt
3. Run: python app.py
4. Open index.html in browser
