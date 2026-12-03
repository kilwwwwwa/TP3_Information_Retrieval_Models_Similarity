# Rapport TP3 : Information Retrieval Models and Similarity

## 1. Méthodologie et prétraitement
- Corpus de 8 documents (`D1` à `D8`) prétraité par mise en minuscules et extraction des tokens (`\b\w+\b`), sans stemming ni suppression des mots vides.
- Même fonction de prétraitement appliquée aux documents et aux requêtes.

## 2. Formules et conventions
- **Modèle booléen** : `AND` (intersection), `OR` (union), `NOT` (complément par rapport à l'univers complet des documents).
- **Jaccard et Dice** : évalués sur les ensembles de termes distincts (convention `1.0` si deux ensembles vides).
- **Cosinus** : $\cos(X, Y) = \frac{X \cdot Y}{\|X\| \|Y\|}$ (retourne `0.0` si au moins un vecteur est nul).
- **TF-IDF** : $TF(t, d)$ brut, $IDF(t) = \ln(N / df(t))$, comparé à `TfidfVectorizer(smooth_idf=False, sublinear_tf=False, norm=None)`.
- **BM25** : $IDF(t) = \ln\left(1 + \frac{N - df(t) + 0.5}{df(t) + 0.5}\right)$, avec termes répétés comptabilisés dans la requête.

## 3. Résultats clés et comparaison des modèles
- Les fichiers complets des résultats sont enregistrés dans `report/results/` (`similarity_results.csv`, `tfidf_results.csv`, `bm25_parameter_comparison.csv`).
- Le modèle booléen retourne un ensemble non ordonné, tandis que Jaccard, Dice, TF-IDF/Cosinus et BM25 produisent un classement.
- $k_1$ contrôle la saturation de la fréquence des termes et $b$ contrôle la normalisation selon la longueur des documents.

## 4. Discussion et conclusion
- Un score numérique élevé reflète une similarité lexicale mais ne garantit pas à lui seul la pertinence sémantique pour l'utilisateur.
