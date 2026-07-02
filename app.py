from flask import Flask, render_template, request, redirect, session
import os
import matplotlib
matplotlib.use('Agg') # Empêche les erreurs de thread GUI
import matplotlib.pyplot as plt
import time
import pandas as pd

import psycopg2
from psycopg2.extras import DictCursor
import bcrypt



from utils.data_loader import load_data
from utils.recommendation import generate_recommendation
from models.sarimax_model import predict_sarimax
from models.informer_simple import predict_informer_simple
from models.informer_improved import predict_informer_improved

app = Flask(__name__)
app.secret_key = "forecast_secure_session_key"

def get_db_connection():
    conn = psycopg2.connect(
        host="localhost",
        database="users",
        user="postgres",
        password="postgrehafida"
    )
    return conn


def ensure_users_table():
    """Create the users table if it does not exist."""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            );
            """
        )
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        print(f"Warning: could not ensure users table exists: {e}")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html", hide_nav_buttons=True)
        
    email = request.form.get("email")
    password = request.form.get("password")
    confirm_password = request.form.get("confirm_password") # <-- Récupération du 2ème mot de passe
    
    # Validation stricte demandée par le prof
    if password != confirm_password:
        return render_template("register.html", error="Les mots de passe ne correspondent pas.", hide_nav_buttons=True)
        
    if len(password) < 6:
        return render_template("register.html", error="Le mot de passe doit contenir au moins 6 caractères.", hide_nav_buttons=True)
        
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor(cursor_factory=DictCursor)
        
        cursor.execute("SELECT id FROM users WHERE email = %s;", (email,))
        if cursor.fetchone():
            return render_template("register.html", error="Cet email est déjà enregistré.", hide_nav_buttons=True)
            
        cursor.execute("INSERT INTO users (email, password) VALUES (%s, %s);", (email, password))
        conn.commit()
        
        return render_template("index.html", success="Le compte est créé.", time=time)
    except Exception as e:
        print(f"Erreur Register: {e}")
        return render_template("register.html", error="Erreur technique de la base de données.", hide_nav_buttons=True)
    finally:
        try:
            if cursor:
                cursor.close()
            if conn:
                conn.close()
        except Exception as close_err:
            print(f"Erreur lors de la fermeture de la connexion : {close_err}")

@app.route("/")
def index():
    # Render a custom landing page (place hero image at static/images/hero.png)
    # Pass the time module to templates so they can use time.strftime
    return render_template("index.html", time=time)

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html", hide_nav_buttons=True)

    email = request.form.get("email")
    password = request.form.get("password")
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor(cursor_factory=DictCursor)
        
        # Recherche de l'utilisateur
        cursor.execute("SELECT * FROM users WHERE email = %s;", (email,))
        user = cursor.fetchone()
        
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"Erreur de connexion BDD : {e}")
        return render_template("login.html", error="Erreur technique de base de données.", hide_nav_buttons=True)

    # Vérification stricte avec bcrypt
    if not user:
        return render_template("login.html", error="Email ou mot de passe incorrect.", hide_nav_buttons=True)

    stored = user["password"]
    # If stored password looks like a bcrypt hash (starts with $2), verify with bcrypt
    try:
        if isinstance(stored, bytes):
            stored_str = stored.decode("utf-8")
        else:
            stored_str = str(stored)

        if stored_str.startswith("$2"):
            if bcrypt.checkpw(password.encode("utf-8"), stored_str.encode("utf-8")):
                session["user"] = user["email"]
                return redirect("/dashboard")
            else:
                return render_template("login.html", error="Email ou mot de passe incorrect.", hide_nav_buttons=True)
        else:
            # Legacy plaintext password in DB: validate and migrate to bcrypt
            if password == stored_str:
                new_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
                try:
                    conn = get_db_connection()
                    cur = conn.cursor()
                    cur.execute("UPDATE users SET password = %s WHERE id = %s;", (new_hash, user["id"]))
                    conn.commit()
                    cur.close()
                    conn.close()
                except Exception as e:
                    print(f"Warning: could not migrate plaintext password to bcrypt: {e}")

                session["user"] = user["email"]
                return redirect("/dashboard")
            else:
                return render_template("login.html", error="Email ou mot de passe incorrect.", hide_nav_buttons=True)
    except Exception as e:
        print(f"Error during password verification: {e}")
        return render_template("login.html", error="Erreur d'authentification.", hide_nav_buttons=True)
    
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")
    
    df = load_data()
    # On récupère les vrais noms uniques pour la liste déroulante
    items = sorted(df["product_name"].dropna().unique())
        
    return render_template("dashboard.html", items=items)

@app.route("/analyze", methods=["GET", "POST"])
def analyze():
    # Allow GET requests to redirect users back to the dashboard (prevents 405 Method Not Allowed)
    if request.method == "GET":
        if "user" not in session:
            return redirect("/")
        return redirect("/dashboard")

    if "user" not in session:
        return redirect("/")

    product = request.form.get("product")  # Récupère le vrai nom sélectionné (ex: "Lait")
    model_name = request.form.get("model")
    action = request.form.get("action")
    horizon = int(request.form.get("horizon", 7))
    
    df = load_data()
    # FILTRAGE : On isole les données du produit grâce à la colonne product_name
    df_item = df[df["product_name"] == product]
    
    if action == "history":
        plt.figure(figsize=(10, 4.5))
        df_item_sorted = df_item.copy()
        df_item_sorted['date'] = pd.to_datetime(df_item_sorted['date'], dayfirst=True, format='mixed')
        df_item_sorted = df_item_sorted.sort_values('date')
        
        plt.plot(df_item_sorted['date'], df_item_sorted['sales'], label='Ventes Réelles', color='#4e73df', linewidth=2)
        plt.title(f"Historique des ventes - {product} (Store_1)")
        plt.xlabel("Date")
        plt.ylabel("Quantités vendues")
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()
        plt.tight_layout()
        
        plot_path = os.path.join("static", "plots", "history.png")
        plt.savefig(plot_path)
        plt.close()
        
        items = sorted(df["product_name"].dropna().unique())
        return render_template("dashboard.html", 
                               items=items, 
                               graph_path="plots/history.png", 
                               product_selected=product, 
                               model=model_name,
                               horizon=horizon,
                               version=int(time.time()))
        
    elif action == "predict":
        if model_name == "SARIMAX":
            future_dates, forecast, last_real = predict_sarimax(df_item, steps=horizon)
        elif model_name == "Informer Simple":
            future_dates, forecast, last_real = predict_informer_simple(df_item, steps=horizon)
        elif model_name == "Informer Improved":
            future_dates, forecast, last_real = predict_informer_improved(df_item, steps=horizon)
        else:
            future_dates, forecast, last_real = predict_informer_improved(df_item, steps=horizon)
            
        forecast_mean = sum(forecast) / len(forecast) if len(forecast) > 0 else 0
        status, variation = generate_recommendation(last_real, forecast_mean)
        
        plt.figure(figsize=(10, 4.5))
        df_recent = df_item.copy()
        df_recent['date'] = pd.to_datetime(df_recent['date'], dayfirst=True, format='mixed')
        df_recent = df_recent.sort_values('date').tail(15)
        
        plt.plot(df_recent['date'], df_recent['sales'], label='Historique Récent', color='#6c757d', marker='o')
        plt.plot(future_dates, forecast, label=f'Prévisions ({model_name})', color='#e74a3b', linestyle='--', marker='s', linewidth=2)
        
        plt.title(f"Prévisions à {horizon} jours vs Historique - {product}")
        plt.xlabel("Date")
        plt.ylabel("Unités vendues")
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend()
        plt.tight_layout()
        
        forecast_plot_path = os.path.join("static", "plots", "forecast.png")
        plt.savefig(forecast_plot_path)
        plt.close()
        
        formatted_dates = [d.strftime('%Y-%m-%d') for d in future_dates]
        table_data = zip(formatted_dates, forecast)
        
        return render_template("result.html", 
                               product=product, 
                               model=model_name, 
                               last_real=last_real, 
                               forecast_mean=forecast_mean, 
                               variation=variation, 
                               status=status, 
                               table_data=table_data, 
                               graph_path="plots/forecast.png",
                               version=int(time.time()),
                               horizon=horizon)
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

if __name__ == "__main__":
    # Ensure users table exists before starting the app
    try:
        ensure_users_table()
    except Exception:
        pass
    app.run(debug=True)