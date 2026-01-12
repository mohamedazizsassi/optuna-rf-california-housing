# Décision de promotion (Pipeline ZenML – RandomForest Regression)

## 1. Contexte

- Pipeline : `rf_training_pipeline`
- Dataset : `california_housing` (scikit-learn, splits CSV en local)
- Outils : ZenML + MLflow

## 2. Runs de pipeline testés

| Run | n_estimators | max_depth | exp_name               | mean_rmse | mean_mae | mean_r2 |
|-----|--------------|-----------|------------------------|-----------|----------|---------|
|  1  |        |       |                              |        |           |        |
|  2  |        |       |                              |        |           |        |
|  3  |        |       |                              |        |           |        |
|  4  |        |       |                              |        |           |        |

## 3. Analyse rapide

- Meilleur run (critère principal : RMSE minimal) :
- Robustesse / généralisation (écart CV vs test) :
- Stabilité / reproductibilité (seed, variance) :
- Observations sur les artefacts (modèle, métriques MLflow) :

## 4. Décision

- Modèle **proposé pour Staging / NON-promu** :
- Justification (performance, risques, coût, temps d'entraînement) :

## 5. Rôle du pipeline ZenML (réflexion courte)

- Intérêt d'avoir structuré le flux en steps + pipeline :
- Ce que ZenML apporte par rapport au script brut (TP4) :
- Idées pour une future intégration CI/CD/CT avec GitLab CI :
