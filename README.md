# Emotion Classification: RNN vs LSTM vs GRU

Classification d'émotions dans des textes courts en anglais (6 classes) avec trois réseaux récurrents Keras, **SimpleRNN**, **LSTM** et **GRU**, comparés à prétraitement et architecture identiques.

> **Résultat principal :** GRU > LSTM > RNN. Meilleur modèle : **GRU profond**, 90,7 % d'accuracy et 0,862 de F1 macro sur le jeu de test.

## Objectif

Comparer l'effet du type de cellule récurrente sur une tâche de classification d'émotions. Les trois notebooks partagent exactement le même jeu de données et la même chaîne de prétraitement. Seule la couche récurrente change.

Pour chaque famille, trois variantes sont entraînées, soit **9 modèles** :

| Variante | Architecture |
|---|---|
| Simple | Embedding(128) → SpatialDropout(0,2) → couche récurrente (64) → Dropout(0,3) → Dense(6, softmax) |
| Bidirectionnelle | Idem, avec la couche récurrente dans `Bidirectional` |
| Profonde | Embedding(128) → SpatialDropout(0,2) → 3 couches récurrentes (64, 32, 16) avec Dropout(0,3) → Dense(6, softmax) |

## Jeu de données

Textes courts en anglais, chacun associé à une émotion : `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`.

| Jeu | Taille brute | Après nettoyage |
|---|---|---|
| Entraînement | 16 000 | 15 983 (32 136 après augmentation) |
| Validation | 2 000 | 1 997 |
| Test | 2 000 | 2 000 |

Le jeu est fortement déséquilibré : `joy` et `sadness` représentent environ 63 % de l'entraînement, `surprise` seulement 3,6 %.

## Prétraitement (commun aux 3 notebooks)

1. **Nettoyage** : minuscules, suppression des URL, des caractères spéciaux et des espaces multiples.
2. **Dédoublonnage** : suppression des doublons et des textes d'entraînement/validation présents dans le test (pas de fuite de données).
3. **Augmentation** (entraînement uniquement) : remplacement par un synonyme WordNet ou suppression d'un mot, avec une liste de mots protégés.
4. **Équilibrage** : chaque classe est amenée à 5 356 exemples (32 136 au total). Validation et test restent inchangés.
5. **Tokenisation** : Tokenizer Keras, vocabulaire de 16 315 mots, jeton `<OOV>`.
6. **Padding** : séquences de longueur 42 (95<sup>e</sup> percentile).

Hyperparamètres : Adam, sparse categorical cross-entropy, batch 64, 15 époques max, early stopping sur `val_loss` (patience 3, meilleurs poids restaurés), `SEED = 42`.

## Résultats (jeu de test, 2 000 textes)

| Modèle | Accuracy | F1 macro |
|---|---|---|
| **GRU profond** | **90,7 %** | **0,862** |
| GRU simple | 90,4 % | 0,862 |
| GRU bidirectionnel | 90,2 % | 0,853 |
| LSTM bidirectionnel | 88,8 % | 0,850 |
| LSTM simple | 89,1 % | 0,840 |
| LSTM profond | 88,5 % | 0,839 |
| RNN bidirectionnel | 82,0 % | 0,778 |
| RNN simple | 79,5 % | 0,743 |
| RNN profond | 78,5 % | 0,741 |

Précision, recall et F1 sont des moyennes macro. Le tableau est trié par F1 macro.

**Observations**

- L'écart entre RNN et les deux autres familles est net (9 à 10 points d'accuracy en moyenne). Celui entre GRU et LSTM est faible (environ 1,5 point).
- Pour LSTM et GRU, la bidirectionnalité et la profondeur n'apportent pas de gain clair : les écarts entre variantes (moins de 1 point) sont dans le bruit statistique.
- `love` et `surprise` restent les classes les plus difficiles (F1 de 0,59 à 0,82).
- Tous les modèles sur-apprennent vite (environ 97 à 98 % en entraînement), d'où l'early stopping.

Le détail complet (courbes d'apprentissage et matrice de confusion de chacun des 9 modèles, F1 par émotion, test sur phrases nouvelles) est dans le rapport PDF.

## Structure du dépôt

```
.
├── Sentiment_analysis.ipynb          # Prétraitement + SimpleRNN (3 variantes)
├── Sentiment_analysis_LSTM.ipynb     # Prétraitement + LSTM (3 variantes)
├── Sentiment_analysis_GRU.ipynb      # Prétraitement + GRU (3 variantes)
├── Rapport.pdf
└── README.md
```

## Installation et exécution

```bash
git clone https://github.com/<votre-utilisateur>/emotion-classification-rnn-lstm-gru.git
cd emotion-classification-rnn-lstm-gru
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn nltk jupyter
jupyter notebook
```

Placez les fichiers CSV d'entraînement, de validation et de test là où les notebooks les chargent (voir les premières cellules), puis exécutez les cellules dans l'ordre. Le premier lancement télécharge WordNet via NLTK pour l'augmentation.

## Limites et pistes

- Chaque modèle n'a été entraîné qu'une seule fois : répéter les entraînements (moyennes et écarts-types) permettrait de départager GRU et LSTM plus solidement.
- Environ la moitié du jeu d'entraînement final est synthétique, ce qui explique probablement la précision plus faible sur `love` et `surprise`.
- Pistes : régularisation plus forte, embeddings pré-entraînés (GloVe), pondération des classes, comparaison avec un Transformer.

## Technologies

Python · TensorFlow / Keras · NLTK · scikit-learn · pandas · Matplotlib · Seaborn
