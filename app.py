
from flask import Flask, render_template, request, redirect, url_for, flash
import joblib
import numpy as np
import pandas as pd
import os

from qml_model import build_model

app = Flask(__name__)
app.secret_key = "secret123"


# -------------------------
# LOAD MODEL
# -------------------------
model = build_model()
model(np.zeros((1,10)))
model.load_weights("models/weights.h5")

scaler = joblib.load("models/scaler.pkl")


# -------------------------
# USER DATABASE
# -------------------------
USER_CSV = "users.csv"

if not os.path.exists(USER_CSV) or os.path.getsize(USER_CSV) == 0:
    df = pd.DataFrame(columns=["username","email","password"])
    df.to_csv(USER_CSV,index=False)


# -------------------------
# HOME
# -------------------------
@app.route("/")
def index():
    return render_template("index.html")


# -------------------------
# SIGNUP
# -------------------------
@app.route("/signup", methods=["GET","POST"])
def signup():

    if request.method == "POST":

        username = request.form["username"]
        email = request.form["email"]
        password = request.form["password"]

        users = pd.read_csv(USER_CSV)

        new_user = pd.DataFrame(
            [[username,email,password]],
            columns=["username","email","password"]
        )

        users = pd.concat([users,new_user],ignore_index=True)
        users.to_csv(USER_CSV,index=False)

        return redirect("/login")

    return render_template("signup.html")


# -------------------------
# LOGIN
# -------------------------
@app.route('/login', methods=['GET','POST'])
def login():

    if request.method == 'POST':

        email = request.form.get('email').strip()
        password = request.form.get('password').strip()

        users_df = pd.read_csv(USER_CSV)

        # clean spaces
        users_df['email'] = users_df['email'].astype(str).str.strip()
        users_df['password'] = users_df['password'].astype(str).str.strip()

        match = users_df[
            (users_df['email'] == email) &
            (users_df['password'] == password)
        ]

        if not match.empty:
            return redirect(url_for('form'))
        else:
            return "Invalid email or password"

    return render_template('login.html')
# -------------------------
# FORM PAGE
# -------------------------
@app.route("/form")
def form():
    return render_template("form.html")


# -------------------------
# RESULTS PAGE
# -------------------------
# -------------------------
# RESULTS PAGE / PREDICTION
# -------------------------
@app.route("/results", methods=["POST"])
def results():

    age = float(request.form["age"])
    gender = float(request.form["gender"])
    tb = float(request.form["tb"])
    db = float(request.form["db"])
    alkphos = float(request.form["alkphos"])
    sgpt = float(request.form["sgpt"])
    sgot = float(request.form["sgot"])
    tp = float(request.form["tp"])
    alb = float(request.form["alb"])
    ag = float(request.form["ag"])

    data = np.array([[age, gender, tb, db, alkphos, sgpt, sgot, tp, alb, ag]])

    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)

    result = "Liver Disease Detected" if prediction[0][0] > 0.5 else "No Liver Disease"

    return render_template("results.html", prediction=result)


# -------------------------
# RUN APP
# -------------------------
if __name__ == "__main__":
    app.run(debug=True)

