Ce projet permet de simuler la discrimination/résolution de fréquences dans les nano-NMR à centre NV pour en obtenir des graphes.

Usage: <code>py main.py [-h] [-n NB_ITER] [-noise NOISE] [-pss PHI_SPACE_SIZE] [-ds DATASET_SIZE] [-oss O_SPACE_SIZE] mode algo</code>

avec mode = "disc" (pour la discrimination) ou "reso" (pour la resolution); algo = "bayes"; "corr"; "dl" ou "all" pour choisir la méthode choisie (all permet d'avoir un graphe avec les 3).

Les options permettent de modifier les paramètres de la simulation, elles sont détaillées dans l'aide du programme (<code>py main.py -h</code>) 
