# DonkeyCar en compétition
## Rapport expérimental de Bilal Jaouad · Projet collectif Transformers Prime

**Version retenue : race5.pt.** Pour choisir le pilote, l’équipe a privilégié trois tours propres consécutifs, puis le chrono. Son meilleur réseau a réussi 39 tours sur huit circuits. Une campagne locale sur dix scènes confirme sept circuits et documente les conditions des trois échecs. Ce rapport rassemble les essais de Bilal et la démarche collective ; les chiffres de chaque campagne conservent leur propre dénominateur.

### 1. Objectif et protocoles

L’épreuve porte sur Circuit Launch, Monaco et un circuit désigné le jour de la compétition. Une sortie de piste rend un tour invalide, même si le véhicule rejoint ensuite sa trajectoire. Le pilote reçoit les images de la caméra. Dans la version retenue, il reçoit aussi la vitesse courante. Pendant la collecte, l’expert a accès à la position et à la géométrie de la piste. Pendant la course, ces informations servent à l’arbitrage.

| Mesure | Interprétation |
|---|---|
| MAE de direction | Écart absolu moyen sur le volant normalisé ; ne mesure ni les collisions ni le chrono. |
| Test local de 60 s | Distance parcourue, contact, arrêt, écart latéral et fin de la minute. Une distance calculée sur les seuls succès doit être accompagnée du nombre de départs. |
| Test collectif de course | Trois tours consécutifs, comptés par progression le long de la piste. Chaque faute est journalisée. Le chrono du script utilise 0,05 s par trame. |
| Intervention | Remise sur piste ou action d’assistance, selon le banc. Une série assistée et une course sans remise sur piste ont des critères distincts. |

### 2. Premiers essais locaux · télémétrie, PID et caméra

**Conduite manuelle et automatique.** Les premières sessions ont servi à vérifier le sens des commandes, le retour caméra et l’enregistrement de distance, vitesse, collisions et remises sur piste. Le registre initial conserve 139 résumés horodatés de modes manuel, automatique et vision. Plusieurs sessions sont courtes ou interrompues ; les additionner comme des courses fausserait l’évaluation. [Sessions initiales](preuves/sessions-initiales.csv)

**Premier CNN local, 9 novembre.** Sur generated_track, 8 739 des 8 863 exemples ont été conservés. La séparation par session donne 6 555 exemples d’entraînement, 1 094 de validation et 1 090 de test. Le CNN de 130 089 paramètres a obtenu une MAE test de 0,0812, contre 0,4114 pour un volant fixe à zéro. Dans Unity, à gaz fixes de 0,16, il a parcouru 148,4 m et 148,6 m en 90 s lors des deux premiers départs. Au troisième, il est sorti après 126,2 m. Cette première réussite justifiait un essai multicircuit. [Épisodes vision](preuves/vision-unity.csv)

**Cônes et stabilité.** Une variante plus rapide du PID a d’abord aggravé la tenue de route sur generated_track. Un essai passe de 1,536 à 1,739 unité de vitesse moyenne, tandis que le CTE absolu moyen monte de 0,812 à 1,414 et que l’essai se termine sur incident. Les corrections ont porté sur l’anticipation du virage, le freinage, le roulis et le choix d’un côté de passage pour les cônes. Un benchmark ultérieur à cônes aléatoires totalise 802,43 m et 18 tours selon son propre compteur. Les chargements étaient distincts ; la disposition des cônes peut changer. [Calibration](preuves/calibration-pid.csv) · [Benchmark PID](preuves/pid-rapide.json)

**Première campagne Kaggle.** Les erreurs macro du teacher et du student étaient respectivement 0,0939 et 0,1071. Dans onze essais Unity documentés, dix se sont achevés par freinage préventif et un seul a terminé 60 s. Aucun contact enregistré : le détecteur pouvait immobiliser la voiture avant l’obstacle. Le préchauffage du réseau et la mesure de la latence ont ensuite permis de distinguer les interruptions techniques des erreurs de direction.

### 3. Modèle temporel et optimisation locale

La campagne PID suivante utilise trois images RGB successives, un volant courant et une cible de direction future. Les sessions sont séparées avant l’augmentation. Miroir avec inversion du volant, luminosité et transformations temporellement cohérentes s’appliquent à l’entraînement. Le jeu préparé compte 66 104 exemples de train, 11 164 de validation et 11 246 de test connu. Warren et Waveshare constituent deux jeux supplémentaires exclus de cet entraînement. Le journal de collecte conserve aussi les tentatives rejetées. [Collectes PID](preuves/collectes-pid.csv)

| Modèle et protocole | Monaco | EPITA |
|---|---|---|
| Teacher Kaggle, erreur sur images | 0,0164 sur 692 exemples | 0,0121 sur 458 exemples |
| Student Kaggle, même test | 0,0291 | 0,0263 |
| Teacher initial, conduite sur 60 s | 1/2 ; cône au deuxième départ | 2/2 ; 93,7 m par essai |
| Student initial, conduite sur 60 s | 0/2 ; deux cônes | 0/2 ; une sortie, une collision |
| Affinage et réglage retenu localement | 3/3 ; 141,5 m/min | 3/3 ; 138,1 m/min |

Le teacher temporel compte 3 040 034 paramètres et le student 132 554. L’affinage de la tête de direction a exploité 1 797 exemples, dont des tours récents du PID. Sur deux sessions réservées à la validation, l’erreur moyenne est passée de 0,0154 à 0,0133. La validation sert ici à sélectionner les poids ; l’essai indépendant est la conduite dans Unity.

**Vitesse sous contraintes.** À EPITA, le réglage à 0,60 a semblé prometteur pendant 40 s puis a produit deux sorties de piste lors de la confirmation. Le profil à 0,50 avec réutilisation des caractéristiques des images précédentes a terminé trois minutes cumulées et six tours. À Monaco, le modèle confondait certains cônes ombragés avec le décor. Élargir la détection aux tons bordeaux, limiter le contre-braquage, concentrer le supplément de gaz sur les lignes droites et appliquer un freinage bref a donné 134,7, 145,7 et 144,0 m sur trois minutes indépendantes. Plus agressif, il a atteint 152,1 m/min sur ses deux succès, mais heurté un cône au troisième départ. [Mesures par configuration et par épisode](preuves/vision-unity.csv)

**Transfert.** Avec les mêmes poids et le même réglage EPITA sur dix circuits, un seul des douze départs termine la minute. Sur generated_track, quatre tours précèdent la sortie. Sur les deux circuits réservés, Warren et Waveshare, les quatre départs s’arrêtent sur collision, à environ 10 m et 3,4 m respectivement. L’assistance visuelle fait partie du pilote testé. Cette mesure porte sur ce profil précis, avec peu de départs par scène.

### 4. Démarche collective · de l’expert à race5

L’équipe a enregistré l’image, le volant expert et sa vitesse cible. Le nettoyage écarte les premières trames après placement, les voisinages de collision ou de téléportation et les images quasi immobiles. Les perturbations volontaires sont conservées avec la commande correcte comme étiquette. Le recadrage enlève les 40 lignes supérieures de l’image de 160 × 120 puis ramène le RGB à 80 × 40. Quatre convolutions suivies de deux couches entièrement connectées produisent le volant et une vitesse cible. Une loi de commande transforme l’écart à la vitesse mesurée en gaz ou frein.

| Étape collective | Résultat, limite et correction |
|---|---|
| Expert, v1, v2 | Le test assisté sur huit scènes compte 0, 23 puis 28 interventions. V2 retire generated_road et renforce l’augmentation couleur. La meilleure erreur hors ligne ne donne pas la meilleure conduite. |
| v3 | Premier cycle DAgger : le réseau visite des positions imparfaites et l’expert les étiquette. Total de 20 interventions ; trois sur les circuits d’entraînement. Les limites latérales historiques de Warehouse surestimaient certaines fautes. |
| race1 et race2 | Élargissement des scènes, puis données collectées avec race1. Le train passe de 13 590 à 17 243 trames. Pour race2, le bilan assisté passe de cinq interventions à deux avec les bords mesurés. Le changement d’arbitrage affecte la comparaison. |
| race3 et race3_cam | 21 069 trames pour race3 ; zéro intervention sur sept circuits sur huit en évaluation assistée. En course, race3 échoue trois fois sur Circuit Launch. Les oscillations dans le S révèlent une limite masquée par le protocole précédent. |
| race4 | DAgger avec et sans perturbations ; 28 028 trames. Circuit Launch et Monaco passent trois séries chacun. Generated Track n’en réussit qu’une sur quatre à pleine vitesse. Mountain Track reproduit un défaut dans le même virage. |
| race5 | Sixième cycle ciblé sur Generated Track et Mountain Track. 30 423 trames d’entraînement, MAE validation 0,076. Les partitions évoluent avec les nouvelles données, ce qui limite la comparaison des MAE entre cycles. |

Les huit circuits finaux du groupe ont participé à la démarche de développement. Monaco et Warehouse étaient réservés dans les premières expériences, puis intégrés à la famille race. Les 39 tours démontrent une conduite reproductible dans les conditions du groupe ; ils ne constituent pas une évaluation sur huit circuits inédits. [Protocole, ablations, tableaux et chronos collectifs](../../ML_PIPELINE.md)

### 5. Reproduction indépendante du modèle final

Le fichier de poids local correspond au modèle du dépôt amont (SHA-256 : 86060443253676eb6610c64909f8612240facef4bf7d44c1388c7a8e65fc937a). La série locale du 8 décembre utilise race.py, trois tours demandés, le même checkpoint et les réglages par défaut. Le tableau compare les meilleurs tours propres publiés par le groupe aux chronos de la série locale principale.

| Circuit | Groupe · meilleur tour | Local · trois tours ou motif d’arrêt |
|---|---:|---|
| Circuit Launch | 14,20 s | 15,45 / 14,35 / 14,45 s |
| EPITA | 16,00 s | 16,60 / 15,85 / 15,75 s |
| Warren | 12,85 s | 13,65 / 12,55 / 12,65 s |
| Generated Track | 8,25 s | 9,10 / 8,30 / 8,30 s |
| Mountain Track | 16,65 s | 17,70 / 16,75 / 16,70 s |
| Warehouse | 11,80 s | 12,80 / 11,85 / 11,80 s |
| Waveshare | 4,85 s | 4,80 / 4,90 / 4,80 s |
| Monaco | 18,90 s | 20,10 / 19,05 s propres puis interruption de télémétrie ; reprise sans tour complet |
| SparkFun AVC | Hors sélection | Sortie, contact HayBale, immobilisation avant le premier tour |
| Generated Road | Hors sélection | Tracé ouvert ; sorties enregistrées puis interruption de télémétrie |

Un essai local antérieur, isolé sur Monaco, avait réussi les trois tours en 19,90 / 18,75 / 18,75 s. Le registre de décembre conserve également la première série interrompue et les connexions refusées. Ces dernières ne sont pas des essais de conduite. [Registre race5](preuves/race5-local.csv) · [Chronos publiés par le groupe](../../logs/race_tests.txt)

### 6. Choix final, limites et reproduction

**race5.pt est la version de compétition retenue.** Ses 383 378 paramètres suffisent à produire les deux commandes apprises sur CPU. Le groupe dispose d’une série complète de courses sans assistance ; les essais locaux retrouvent des chronos proches sur sept circuits. L’écart de taille avec le teacher temporel ne permet pas d’isoler l’effet de l’architecture : données, entraînement, entrées, commande des gaz et arbitrage diffèrent aussi. La variante race5_cam retire la vitesse de l’entrée du CNN ; sa commande longitudinale utilise encore la vitesse mesurée.

Pour reproduire les mesures, ouvrir SDSandbox sur son menu, installer les dépendances, exécuter check_setup.py puis race.py avec la scène, les trois tours et le checkpoint explicitement choisis. Garder les échecs, les chronos de chaque tour et les interruptions techniques. Les règles sur les cônes du banc local et les contacts reçus par race.py ont des mécanismes différents. Un essai raté sans télémétrie ne tranche pas sur le comportement du modèle. Les anciens jeux d’images ne sont pas distribués dans ce fork ; les checkpoints collectifs et les scripts de génération sont disponibles. Le RL résiduel reste une piste d’étude, sans résultat expérimental revendiqué ici.

### Sources et attribution

- [Projet collectif et auteurs](../../README-equipe.md) · [Version amont consultée](https://github.com/meddhajji/donkeycar-autopilot/tree/7666dc48d638c05dab837a3d153923428dad9de8)
- [Rapport remis par l’équipe](rapport-remis.pdf) · [Rapport amont](../../report/report.pdf) · [Notes de calibration](../../SETUP_NOTES.md)
- [Registres locaux](preuves/) : une ligne par session, tentative de collecte ou épisode disponible. Les registres se recoupent selon le banc et ne doivent pas être additionnés.
