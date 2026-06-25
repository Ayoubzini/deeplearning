# Projet Deep Learning EMSI — 4 modules PyTorch

Projet integrateur couvrant les trois familles de modeles du module Deep Learning (EMSI) plus un projet de regression tabulaire.

## Structure

| Module | Dossier | Type | Dataset | Architecture |
|--------|---------|------|---------|--------------|
| **1. MLP Regression** | `house-price-prediction/` | Regression tabulaire | California Housing | Dense 8 -> 64 -> 32 -> 1 |
| **2. MLP Classification** | `mlp-classification/` | Classification tabulaire | Breast Cancer Wisconsin | MLP Sequential + Custom |
| **3. CNN** | `cnn-classification/` | Vision par ordinateur | Fashion-MNIST | LeNet vs MLP |
| **4. RNN** | `rnn-sentiment/` | Donnees sequentielles | IMDb | RNN / LSTM / GRU |

## Installation

Chaque module a son propre `requirements.txt`. Exemple :

```bash
cd mlp-classification
pip install -r requirements.txt
python main.py
```

## Contenu par module (aligne EMSI)

### Module 1 — House Price (regression MLP)
- StandardScaler, MSELoss + Adam
- Metriques : MAE, RMSE, scatter plot
- Comparaison avec regression lineaire sklearn

### Module 2 — MLP Classification (Partie I)
- `nn.Sequential` **et** classe personnalisee
- 3 initialisations : Xavier, gaussienne, constante
- `named_parameters()`, `state_dict()`, sauvegarde/rechargement
- Metriques : accuracy, precision, recall, F1, matrice de confusion

### Module 3 — CNN (Partie II)
- LeNet-style CNN sur Fashion-MNIST
- Comparaison MLP vs CNN sur le meme dataset
- Matrice de confusion, courbes loss/accuracy

### Module 4 — RNN (Partie III)
- Tokenisation, vocabulaire, padding
- Comparaison RNN simple / LSTM / GRU
- Gradient clipping (BPTT)
- Metriques : accuracy, F1, matrice de confusion

## Lancement rapide

```bash
# Module 1
cd house-price-prediction && python main.py

# Module 2
cd ../mlp-classification && python main.py

# Module 3
cd ../cnn-classification && python main.py

# Module 4 (telecharge IMDb ~80 Mo au premier lancement)
cd ../rnn-sentiment && python main.py
```

## Notebooks

Le notebook `house-price-prediction/notebooks/house_price_prediction.ipynb` couvre le module 1 en detail.

## Livrables EMSI

Chaque module genere automatiquement :
- `outputs/models/` — checkpoints PyTorch
- `outputs/figures/` — graphiques
- `outputs/reports/` — rapports de metriques
"# projet-deeplearning" 
