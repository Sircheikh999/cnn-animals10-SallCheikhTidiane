# Animals-10 — CNN de zéro vs transfert d’apprentissage (Google Colab)

## Objectif
Comparer un CNN entraîné de zéro à ResNet-18 préentraîné sur les dix classes d’Animals-10. Quatre expériences indépendantes sont exécutées : CNN+SGD, CNN+Adam, ResNet-18+SGD et ResNet-18+Adam.

## Exécution dans Google Colab
1. Ouvrir `notebook.ipynb` dans Google Colab.
2. Choisir un GPU dans **Exécution → Modifier le type d’exécution** si disponible.
3. Exécuter toutes les cellules dans l’ordre.
4. Le notebook télécharge Animals-10 depuis Kaggle avec KaggleHub et repère automatiquement `raw-img`. Si Kaggle demande une authentification, importer `kaggle.json` lorsqu’il est demandé. Ne jamais publier ce fichier.
5. Le projet est créé dans `/content/Animals10_Project`.

Source du dataset : https://www.kaggle.com/datasets/alessiocorrado99/animals10

## Protocole
- 10 classes, mapping `class_to_idx` sauvegardé.
- Graine : 42.
- Audit des images : vérification d’ouverture, exclusions des fichiers illisibles, détection des doublons exacts ; exclusions documentées dans `artifacts/exclusions.csv`.
- Partition stratifiée 70 % / 15 % / 15 %, sauvegardée dans `artifacts/split.csv`.
- Images 224×224, batch size 32, maximum 12 époques, early stopping patience 4.
- Augmentation appliquée au train uniquement ; validation/test déterministes.
- Critère de sélection : meilleur F1 macro validation.
- Le test est utilisé une seule fois après sélection d’un modèle par famille.

## Modèles
- CNN personnel : quatre blocs convolution + BatchNorm + ReLU + MaxPool + Dropout, initialisation aléatoire.
- Transfert : `torchvision.models.resnet18` avec `ResNet18_Weights.IMAGENET1K_V1`. Backbone gelé, tête à dix sorties entraînée ; BatchNorm du backbone conservées en mode évaluation.
- Optimiseurs : SGD (momentum 0.9) et Adam. Les learning rates sont définis dans le notebook et accompagnés d’un scheduler `ReduceLROnPlateau`.

## Résultats et fichiers
Le notebook génère les historiques par époque, le résumé des quatre expériences, la sélection sur validation, les métriques test, les rapports par classe, les matrices de confusion, les courbes et les exemples d’erreurs dans `results/`. Les métadonnées et partitions sont dans `artifacts/`.

Les scores ne sont pas préremplis : ils doivent être produits en exécutant les quatre entraînements sur le corpus complet. Les checkpoints `.pth` restent dans `checkpoints/` et ne doivent pas être déposés sur GitHub.

## Reproductibilité et limites
La graine est fixée à 42 et les partitions sont sauvegardées. Des variations peuvent subsister selon le GPU, les versions et les opérations CUDA. Une seule graine ne suffit pas à mesurer la variabilité statistique. Le backbone ResNet-18 est gelé ; un fine-tuning partiel et plusieurs graines constituent des pistes d’amélioration.

## Dépendances
Voir `requirements.txt`. PyTorch et Torchvision sont installés dans Colab ; si vous exécutez ailleurs, installez-les selon votre environnement : https://pytorch.org/get-started/locally/.
