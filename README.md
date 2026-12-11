# DonkeyCar Autopilot

**Conduite autonome en simulation par apprentissage supervisé.** Un réseau PyTorch de 383 378 paramètres prédit le volant et la vitesse cible à partir de la caméra et de la vitesse mesurée. L’objectif de compétition est de terminer trois tours consécutifs sans contact ni sortie de piste.

![Vues des huit circuits et meilleurs chronos mesurés par l’équipe](docs/banner.png)

Projet collectif **Transformers Prime** de Wendmanegda Barthélémy KABORE, Mohamed HAJJI, Bilal JAOUAD, Marouane ZEMRANI et Yassine HANNANE, réalisé dans le cadre du cours de Réda DEHAK. Ce fork de Bilal Jaouad conserve le code, les poids et l’historique du groupe. Il ajoute les expériences locales de calibration et d’apprentissage ainsi qu’une reproduction du test final. [Dépôt de l’équipe](https://github.com/meddhajji/donkeycar-autopilot) · [Documentation originale](README-equipe.md)

[Modèles personnels, résultats par version et notebooks d’entraînement sur deux T4](experiences/README.md)

## Résultats clés

| Expérience | Résultat observé |
|---|---|
| Version retenue par le groupe · race5 | 13 séries réussies sur 13, soit 39 tours propres sur huit circuits |
| Reproduction locale · même checkpoint | 7 circuits sur 10 ont atteint trois tours propres ; Monaco interrompu, SparkFun bloqué, Generated Road ouvert |
| Variante temporelle locale · Monaco | 141,5 m/min sur trois essais de 60 s sans incident après réglage de l’accélération et du freinage |
| Généralisation du profil temporel EPITA | 1 essai sur 12 termine la minute sur un ensemble de dix circuits ; quatre collisions en quatre départs sur les deux circuits réservés |

Les deux dernières lignes utilisent un autre pilote et un autre protocole. Les chronos de course, les distances en une minute et les erreurs sur images répondent à des questions différentes.

## Documentation

- [Rapport expérimental complet en français](docs/bilan/RAPPORT.md) · [Version PDF](docs/bilan/bilan-experimental.pdf)
- [Rapport original remis par le groupe](docs/bilan/rapport-remis.pdf) · [Édition du rapport présente en amont](report/report.pdf)
- [Registres des essais locaux](docs/bilan/preuves/) · [Journaux du groupe](logs/)
- [Données, architecture et six cycles de DAgger](ML_PIPELINE.md) · [Calibration du simulateur](SETUP_NOTES.md)

## Reproduire une course

Avec Python 3.10 ou plus récent et le simulateur SDSandbox ouvert sur son menu, depuis la racine du dépôt :

```bash
python -m pip install -r requirements.txt
python check_setup.py
python race.py --scene mini_monaco --laps 3 --model models/race5.pt
```

Le client utilise le port local 9091. Le journal de chaque essai est écrit dans `logs/` ; utiliser `--log nom_unique` pour conserver plusieurs départs. Un résultat PASS exige trois tours complets sans faute. Le premier tour inclut le départ arrêté. Les poids fournis permettent l’inférence sur CPU. Les commandes pour reconstruire les données et entraîner les différentes versions figurent dans le [protocole collectif](ML_PIPELINE.md).
