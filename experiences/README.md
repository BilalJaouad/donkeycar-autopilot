# Modèles expérimentaux de Bilal Jaouad

Ces archives couvrent les essais personnels réalisés avant la sélection collective de race5. Chaque ligne donne accès aux poids et à la mesure disponible. La MAE exprime l’erreur absolue moyenne du volant normalisé. Les circuits et les partitions changent selon les campagnes. La comparaison sur piste figure dans le [rapport expérimental](../docs/bilan/RAPPORT.md).

## Comment les pilotes ont été entraînés

1. **Premiers pilotes locaux.** Les images et la direction du pilote de référence sont alignées par session. Le CNN apprend à prédire la direction sur des images recadrées. Les variantes explorent aussi la direction future et une séquence de trois images. La famille Road extrait du RGB la géométrie du marquage jaune, puis ajuste un régresseur ExtraTrees. Le dossier local conserve la dernière version disponible des scripts de ces familles. Les journaux de chaque version donnent les effectifs et les résultats effectivement enregistrés. [CNN](local/vision/train.py) · [ExtraTrees](local/vision/train_road.py)
2. **Trois campagnes Kaggle sur deux T4.** Chaque dossier contient le notebook de la campagne et sa version des modules Python. Les cellules décrivent les données attendues, les commandes d’entraînement du teacher et du student et l’export des meilleurs poids. Pour rejouer une campagne, il faut rattacher son jeu de données dans Kaggle et choisir deux T4. Les images brutes sont distribuées séparément du code. [Première campagne](01-multicircuit) · [PID v2](02-pid-v2) · [Monaco et EPITA](03-monaco-epita)
3. **Campagne Monaco et EPITA.** Le PID fournit la supervision. Les sessions sont réparties entre entraînement, validation et test avant augmentation. Trois images successives permettent de prédire le volant courant et futur. Le teacher est entraîné sur plusieurs circuits puis affiné sur les cibles avec des augmentations légères. Le student compact utilise la distillation. Les dossiers teacher et student contiennent les configurations finales, les historiques par époque et les erreurs de test par circuit.
4. **Affinage compétition.** L’encodeur du teacher est gelé. La tête est ajustée sur 1 797 exemples avec deux sessions indépendantes pour sélectionner les poids. Les fichiers Monaco et EPITA conservent aussi les réglages de conduite testés. La MAE du fichier principal concerne l’affinage commun. Les effets du freinage, des gaz et du passage des cônes se lisent dans les essais chronométrés. [Script](local/vision/competition_fit.py) · [Séparation des sessions](models/competition-v1/fit.json) · [Résultats en conduite](../docs/bilan/preuves/vision-unity.csv)

## Poids et mesures archivées

| Fichier de modèle | MAE de direction ou essai associé |
|---|---|
| [competition-v1/best.pt](models/competition-v1/best.pt) | 0.0133 (validation après affinage) · [mesures](models/competition-v1/fit.json) |
| [competition-v1/epita-cached.pt](models/competition-v1/epita-cached.pt) | Profil de conduite · [essais Unity](../docs/bilan/preuves/vision-unity.csv) |
| [competition-v1/epita-corner.pt](models/competition-v1/epita-corner.pt) | Profil de conduite · [essais Unity](../docs/bilan/preuves/vision-unity.csv) |
| [competition-v1/epita-fast.pt](models/competition-v1/epita-fast.pt) | Profil de conduite · [essais Unity](../docs/bilan/preuves/vision-unity.csv) |
| [competition-v1/monaco-approach.pt](models/competition-v1/monaco-approach.pt) | Profil de conduite · [essais Unity](../docs/bilan/preuves/vision-unity.csv) |
| [competition-v1/monaco-braking.pt](models/competition-v1/monaco-braking.pt) | Profil de conduite · [essais Unity](../docs/bilan/preuves/vision-unity.csv) |
| [competition-v1/monaco-corner.pt](models/competition-v1/monaco-corner.pt) | Profil de conduite · [essais Unity](../docs/bilan/preuves/vision-unity.csv) |
| [competition-v1/monaco-straights.pt](models/competition-v1/monaco-straights.pt) | Profil de conduite · [essais Unity](../docs/bilan/preuves/vision-unity.csv) |
| [competition-v1/monaco-stripe.pt](models/competition-v1/monaco-stripe.pt) | Profil de conduite · [essais Unity](../docs/bilan/preuves/vision-unity.csv) |
| [competition-v1/monaco.pt](models/competition-v1/monaco.pt) | Profil de conduite · [essais Unity](../docs/bilan/preuves/vision-unity.csv) |
| [kaggle-20261111-224714/student/best.pt](models/kaggle-20261111-224714/student/best.pt) | 0.1130 (test) · [mesures](models/kaggle-20261111-224714/student/test_metrics.json) |
| [kaggle-20261111-224714/teacher/best.pt](models/kaggle-20261111-224714/teacher/best.pt) | 0.0965 (test) · [mesures](models/kaggle-20261111-224714/teacher/test_metrics.json) |
| [kaggle-20261117-232149/student/best.pt](models/kaggle-20261117-232149/student/best.pt) | 0.1038 (test) · [mesures](models/kaggle-20261117-232149/student/test_metrics.json) |
| [kaggle-20261117-232149/teacher/best.pt](models/kaggle-20261117-232149/teacher/best.pt) | 0.0618 (test) · [mesures](models/kaggle-20261117-232149/teacher/test_metrics.json) |
| [kaggle-20261206-214032/student/best.pt](models/kaggle-20261206-214032/student/best.pt) | 0.0472 (test) · [mesures](models/kaggle-20261206-214032/student/test_metrics.json) |
| [kaggle-20261206-214032/teacher/best.pt](models/kaggle-20261206-214032/teacher/best.pt) | 0.0199 (test) · [mesures](models/kaggle-20261206-214032/teacher/test_metrics.json) |
| [road-v3/best.joblib](models/road-v3/best.joblib) | 0.2136 (validation) · [mesures](models/road-v3/metrics.json) |
| [road-v4/best.joblib](models/road-v4/best.joblib) | 0.2595 (validation) · [mesures](models/road-v4/metrics.json) |
| [road-v5/best.joblib](models/road-v5/best.joblib) | 0.1586 (validation) · [mesures](models/road-v5/metrics.json) |
| [road-v6/best.joblib](models/road-v6/best.joblib) | 0.1599 (validation) · [mesures](models/road-v6/metrics.json) |
| [vision-temporal-pretrain/best.pt](models/vision-temporal-pretrain/best.pt) | 0.1232 (minimum de validation) · [mesures](models/vision-temporal-pretrain/history.json) |
| [vision-v1/best.pt](models/vision-v1/best.pt) | 0.0812 (test) · [mesures](models/vision-v1/test_metrics.json) |
| [vision-v2/best.pt](models/vision-v2/best.pt) | 0.0858 (validation) · [mesures](models/vision-v2/metrics.json) |
| [vision-v3/best.pt](models/vision-v3/best.pt) | 0.1721 (validation) · [mesures](models/vision-v3/metrics.json) |

[Empreintes SHA-256 des fichiers publiés](SHA256SUMS) · [Entraînement et résultats du modèle collectif retenu](../ML_PIPELINE.md)
