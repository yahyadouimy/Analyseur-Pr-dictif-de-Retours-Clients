# Étape 1 : L'Image de Base
# Ceci indique à Docker de commencer à partir d'une version de Python prédéfinie et légère.
FROM python:3.9-slim

# Étape 2 : Définir le répertoire de travail à l'intérieur du conteneur
WORKDIR /app

# Étape 3 : Copier les fichiers nécessaires dans le conteneur
# D'abord, nous copions uniquement le fichier des dépendances.
COPY requirements.txt .

# Étape 4 : Installer les Bibliothèques
# Cette approche accélère le build. Docker ne réinstallera pas les dépendances si ce fichier n'a pas changé.
RUN pip install --no-cache-dir -r requirements.txt

# Étape 5 : Maintenant, copier le reste du projet
COPY . .

# Étape 6 : Exposer le port sur lequel l'application s'exécutera
EXPOSE 8501

# Étape 7 : La commande qui sera exécutée au démarrage du conteneur
CMD ["streamlit", "run", "app.py"]