# FinPredict2 - Bourse de Casablanca ML API

![Status](https://img.shields.io/badge/Status-Production--Ready-green)
![Version](https://img.shields.io/badge/Version-2.0.0-blue)
![Architecture](https://img.shields.io/badge/Architecture-Full--Stack-orange)

**FinPredict2** est une plateforme avancée d'analyse financière et de prédiction boursière dédiée au marché marocain (Bourse de Casablanca - BVC). Elle combine la puissance du Machine Learning avec une interface utilisateur moderne et un assistant IA interactif.

---

##  Fonctionnalités Clés

- **Prédictions Multi-Modèles** : 
    - Direction du marché (Hausse/Baisse) via **Random Forest Classifier**.
    - Rendement à 30 jours (ROI) via **XGBoost Regressor**.
    - Prix cible du lendemain via **Random Forest Regressor**.
- **Dashboard Interactif** : Visualisation en temps réel des indicateurs techniques et des simulations de capital.
- **FinBot (AI Chatbot)** : Assistant intelligent spécialisé dans le marché marocain, alimenté par **GPT-4o-mini**, capable d'analyser le contexte des prédictions.
- **Sécurité Bancaire** : Authentification par jetons **JWT** et hachage de mots de passe **PBKDF2-SHA256**.
- **Architecture Dockerisée** : Déploiement simplifié et reproductible via Docker & Docker Compose.

---

##  Stack Technique

- **Backend** : FastAPI (Python 3.10)
- **Base de Données** : SQLite avec SQLAlchemy (ORM)
- **Machine Learning** : Scikit-Learn, XGBoost, Pandas, Numpy, Joblib
- **IA Générative** : OpenAI API (GPT-4o-mini)
- **DevOps** : Docker, Docker Compose, Pytest (Testing)
- **Frontend** : Vanilla HTML/CSS/JS (Dashboard dynamique)

---

##  Structure du Projet

```text
finpredict2/
├── dashboard/          # Interface utilisateur (HTML/CSS/JS)
├── data/               # Données boursières (Raw & Processed)
├── models/             # Modèles d'IA entraînés (.joblib, .pkl)
├── notebooks/          # Exploration de données et recherche ML
├── scripts/            # Scripts d'automatisation (Entraînement)
├── src/                # Code source de l'API
│   ├── api/            # Endpoints, Auth, Database, Chatbot
│   ├── models/         # Définition des classes de modèles IA
│   └── training/       # Pipeline d'entraînement
├── tests/              # Suite de tests (Unitaires, Intégration, Sécurité)
├── Dockerfile          # Configuration de l'image Docker
└── docker-compose.yml  # Orchestration des services
```

---

##  Installation et Lancement

### Option 1 : Avec Docker (Recommandé)
```bash
# Lancer l'application
docker-compose up -d --build
```
L'API sera disponible sur : `http://localhost:8000`

### Option 2 : Installation Locale
1. Cloner le dépôt : `git clone <votre-repo>`
2. Créer un environnement virtuel : `python -m venv .venv`
3. Activer l'environnement : `.venv\Scripts\activate` (Windows) ou `source .venv/bin/activate` (Linux/Mac)
4. Installer les dépendances : `pip install -r requirements.txt`
5. **Entraîner les modèles** (non inclus dans Git) :
   ```bash
   python scripts/train_roi_model.py
   python scripts/train_direction_model.py
   python scripts/train_price_model.py
   ```
6. Lancer le serveur : `python src/api/main.py`

> **Note** : Les fichiers de modèles entraînés (`.joblib`, `.pkl`) ne sont pas inclus dans le dépôt Git en raison de leur taille. Vous devez les générer localement en exécutant les scripts d'entraînement.

---

##  Tests et Qualité
Le projet inclut une suite de tests complète pour garantir la stabilité :
- **Authentification** : Validation du login/register.
- **Investissement** : Vérification de l'exactitude des calculs de ROI.
- **Sécurité** : Résilience face aux injections SQL.
- **Modèle** : Détection de drift et vérification de la qualité des données.

```bash
# Lancer les tests
pytest tests/
```

---

##  Auteur
Développé pour l'analyse stratégique de la Bourse de Casablanca.
