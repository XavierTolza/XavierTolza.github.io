---
layout: post
title: Corriger un test des deux barrages avec une simple photo
---
Un test papier, 1 000 petits carrés, et quelqu'un qui doit tous les vérifier à l'œil : c'est la correction du T2B, le test des deux barrages. On a construit un système qui la fait à partir d'une photo de téléphone, en une seconde environ, sans carte graphique. Voici comment il marche, ce qu'il sait faire, et ce qu'il rate encore.

<div class="note" markdown="1">
**Pour aller plus loin** : [la publication scientifique (PDF, en anglais)]({{ site.baseurl }}/files/t2b/t2b-paper.pdf) et [ses sources (ZIP : texte Typst, figures, données, scripts)]({{ site.baseurl }}/files/t2b/t2b-paper-source.zip).

**Qui a fait quoi** : Claude Opus 5.6, l'IA d'Anthropic, a réalisé la plus grande partie du travail et rédigé cet article. Xavier Tolza a encadré le projet et pris les décisions de conception. Le détail est [en fin d'article](#qui-a-fait-quoi).
</div>

## Le test, en deux mots

Le T2B est un test d'attention publié par Zazzo et Stambak. La feuille contient 1 000 symboles : un petit carré d'où part une barre. La barre sort du milieu d'un côté (type A) ou d'un coin (type B), dans une direction parmi huit. Il faut parcourir la feuille et marquer uniquement les symboles qui ressemblent au modèle. Il y a deux feuilles : une avec une seule cible, une avec deux.

<figure>
  <a href="{{ site.baseurl }}/images/t2b/symbols.svg"><img src="{{ site.baseurl }}/images/t2b/symbols.svg" alt="Les huit symboles du test, les cibles des deux feuilles, et un extrait de grille dessiné pour l'exemple."></a>
  <figcaption>Les huit symboles du test, les cibles des deux feuilles, et un extrait de grille dessiné pour l'exemple.</figcaption>
</figure>

Corriger, c'est compter trois choses : les cibles bien marquées, les cibles oubliées (**omissions**) et les symboles marqués à tort (**erreurs**). Rien de compliqué, mais il faut le faire 1 000 fois par feuille.

## Pourquoi une photo complique tout

Avec un scanner, la feuille serait plate, droite et bien éclairée. Une photo de téléphone, c'est autre chose : la feuille est penchée, gondolée, pliée, à moitié dans l'ombre. Si la photo passe par une messagerie, un symbole ne fait plus qu'une dizaine de pixels.

Les marques varient aussi : surligneur, stylo bille, feutre, crayon, un trait, deux traits, un cercle. Et surtout, il y a très peu d'exemples : on disposait de **cinq photos** de vraies feuilles. Un réseau de neurones en réclame plutôt des milliers.

## Une chaîne de cinq étapes

Plutôt qu'un gros modèle qui ferait tout, le système enchaîne des étapes simples. Seules deux d'entre elles utilisent un réseau de neurones : trouver les symboles, et décider si un symbole est marqué. Le reste est de la géométrie, parce qu'on connaît déjà la feuille : une grille de 25 × 40, huit directions possibles.

<figure>
  <a href="{{ site.baseurl }}/images/t2b/pipeline.svg"><img src="{{ site.baseurl }}/images/t2b/pipeline.svg" alt="La chaîne complète. En bleu, les étapes apprises ; en vert, les étapes calculées."></a>
  <figcaption>La chaîne complète. En bleu, les étapes apprises ; en vert, les étapes calculées.</figcaption>
</figure>

## Pas de données ? On les fabrique

Pour entraîner les deux réseaux, on utilise un générateur de fausses feuilles. Il dessine une grille de symboles, ajoute des marques tracées « à la main », plie et gondole le papier, l'éclaire, puis le « photographie » avec du flou, du bruit et de la compression.

<figure>
  <a href="{{ site.baseurl }}/images/t2b/samples.jpg"><img src="{{ site.baseurl }}/images/t2b/samples.jpg" alt="Des feuilles générées et un détail de chacune. Aucune vraie feuille n'est montrée dans cet article : elles peuvent contenir des informations personnelles, et le test imprimé est protégé par le droit d'auteur."></a>
  <figcaption>Des feuilles générées et un détail de chacune. Aucune vraie feuille n'est montrée dans cet article : elles peuvent contenir des informations personnelles, et le test imprimé est protégé par le droit d'auteur.</figcaption>
</figure>

L'avantage est double. On produit autant d'images qu'on veut, et on connaît la bonne réponse pour chaque symbole. Au total : 2 600 feuilles pour le premier réseau, 1 030 pour le second.

## Étape 1 : trouver les 1 000 symboles

Le premier réseau est **YOLO11n**, un petit détecteur d'objets de 2,6 millions de paramètres. Il ne part pas de zéro. Il a déjà été *pré-entraîné* sur COCO, une grande base de photos du quotidien, où il a appris à voir des bords, des formes et des textures. On l'a ensuite *ajusté* à notre tâche : 8 passages sur 6 000 morceaux de feuilles, soit 589 060 symboles. Durée : 3 h 46 sur un processeur ordinaire à quatre cœurs.

<figure>
  <a href="{{ site.baseurl }}/images/t2b/detector_training.svg"><img src="{{ site.baseurl }}/images/t2b/detector_training.svg" alt="L'ajustement du détecteur. Les trois « pertes » mesurent l'erreur du réseau : plus elles baissent, mieux c'est. À droite, la précision moyenne sur des feuilles jamais vues."></a>
  <figcaption>L'ajustement du détecteur. Les trois « pertes » mesurent l'erreur du réseau : plus elles baissent, mieux c'est. À droite, la précision moyenne sur des feuilles jamais vues.</figcaption>
</figure>

### L'erreur n'était pas là où on la cherchait

Premier bilan sur 300 feuilles de test : le détecteur retrouve 96 % des symboles. Pas mal, mais 4 % d'oublis sur 1 000 symboles, cela fait 40 cases perdues par feuille.

En regardant ses « erreurs » une par une, surprise : ses cadres étaient bien posés sur les symboles. C'est la **réponse attendue** qui était à côté. Quand le générateur gondolait le papier, il déplaçait l'image dans un sens et les étiquettes avec une formule qui n'en était pas tout à fait l'inverse. Sur les feuilles très pliées, l'écart devenait visible.

<figure>
  <a href="{{ site.baseurl }}/images/t2b/labels.jpg"><img src="{{ site.baseurl }}/images/t2b/labels.jpg" alt="En orange, la position annoncée par le générateur ; en bleu, la vraie. À droite : 5,2 % des étiquettes recouvrent mal leur symbole (recouvrement inférieur à 0,5)."></a>
  <figcaption>En orange, la position annoncée par le générateur ; en bleu, la vraie. À droite : 5,2 % des étiquettes recouvrent mal leur symbole (recouvrement inférieur à 0,5).</figcaption>
</figure>

On a rejoué le générateur à l'identique pour calculer les positions exactes, puis refait la mesure sans toucher au réseau :

| 300 feuilles de test | Avec les étiquettes du générateur | Avec les positions exactes |
|---|---|---|
| Symboles retrouvés (rappel) | 96,0 % | **99,0 %** |
| Détections correctes (précision) | 96,3 % | **99,4 %** |
| Type A ou B confondu | 4 sur 141 298 | 4 sur 145 736 |

Les oublis restants se concentrent sur quelques feuilles difficiles : 10 % des feuilles contiennent 87 % des symboles manqués.

<figure>
  <a href="{{ site.baseurl }}/images/t2b/detector_results.svg"><img src="{{ site.baseurl }}/images/t2b/detector_results.svg" alt="Le détecteur en détail. Les petits symboles sont les plus souvent manqués, et les erreurs se concentrent sur peu de feuilles."></a>
  <figcaption>Le détecteur en détail. Les petits symboles sont les plus souvent manqués, et les erreurs se concentrent sur peu de feuilles.</figcaption>
</figure>

## Étapes 2 et 3 : la grille et la barre

Le détecteur donne des cadres en vrac. Il faut maintenant savoir lequel est en ligne 12, colonne 7. Le programme part d'un symbole central, repère ses voisins, puis avance de proche en proche en réajustant à chaque pas la direction et l'écart. Il suit ainsi la perspective et les courbures du papier.

Comme il connaît la taille de la grille, il sait aussi **ce qui manque**. Si une case est vide, il relance le détecteur juste à cet endroit, en étant moins exigeant. Sur les cinq vraies photos, il retrouve la grille complète : 1 000 symboles, 500 de chaque type.

Pour lire la barre, pas besoin de réseau. On redresse chaque symbole, on cherche l'encre dans un anneau autour du carré, et la direction où il y en a le plus est celle de la barre. L'erreur médiane est de 0,7°.

## Étape 4 : marqué ou pas ?

C'est l'étape la plus délicate. La première version utilisait des règles écrites à la main : « il y a de la couleur, donc c'est surligné », « il y a une ligne droite, donc c'est barré ». Cela marchait bien pour le surligneur, et presque jamais pour le crayon.

<figure>
  <a href="{{ site.baseurl }}/images/t2b/crops.png"><img src="{{ site.baseurl }}/images/t2b/crops.png" alt="Ce que voit le second réseau : des vignettes de 32 × 32 pixels, ici agrandies. De gauche à droite, des marques de plus en plus nettes."></a>
  <figcaption>Ce que voit le second réseau : des vignettes de 32 × 32 pixels, ici agrandies. De gauche à droite, des marques de plus en plus nettes.</figcaption>
</figure>

On a donc entraîné un second réseau, minuscule : **TinyMarkNet**, 48 356 paramètres. C'est environ 50 fois moins que le détecteur, qui est déjà petit ; le fichier pèse 192 Ko. Il répond à deux questions : ce symbole est-il marqué ? La vignette est-elle bien centrée sur un symbole ? La seconde évite de se faire piéger par le cercle d'un voisin qui déborde.

<figure>
  <a href="{{ site.baseurl }}/images/t2b/architecture.svg"><img src="{{ site.baseurl }}/images/t2b/architecture.svg" alt="TinyMarkNet : quatre couches de convolution, puis un résumé (moyenne et maximum) et deux réponses."></a>
  <figcaption>TinyMarkNet : quatre couches de convolution, puis un résumé (moyenne et maximum) et deux réponses.</figcaption>
</figure>

### Choisir la bonne taille

On a comparé seize variantes. Deux enseignements :

- **32 pixels suffisent.** Passer à 48 pixels coûte plus de deux fois plus de calcul pour un gain de 0,4 point. Le noir et blanc fait presque aussi bien que la couleur, mais il rate des surlignages jaunes (96,9 % retrouvés, contre 99,9 % en couleur) : on garde la couleur.
- **Le cadrage est un compromis.** Un cadrage large voit mieux les grands cercles, un cadrage serré voit mieux les traits de crayon.

<figure>
  <a href="{{ site.baseurl }}/images/t2b/mark_ablation.svg"><img src="{{ site.baseurl }}/images/t2b/mark_ablation.svg" alt="À gauche, la qualité selon le coût de calcul. À droite, l'effet du cadrage sur les deux cas les plus difficiles."></a>
  <figcaption>À gauche, la qualité selon le coût de calcul. À droite, l'effet du cadrage sur les deux cas les plus difficiles.</figcaption>
</figure>

### Un entraînement en trois phases

1. **Pré-entraînement** sur des feuilles générées propres : 6 000 itérations.
2. **Dégradations** : on abîme les images (encre pâle, impression trop fine ou trop grasse, flou, plis, poussières) et on reprend pour 1 500 itérations.
3. **Prolongation** avec ces mêmes dégradations : 2 500 itérations.

Le tout prend une heure, toujours sans carte graphique.

<figure>
  <a href="{{ site.baseurl }}/images/t2b/mark_training.svg"><img src="{{ site.baseurl }}/images/t2b/mark_training.svg" alt="Les trois phases. L'erreur remonte entre la première et la deuxième : le réseau devient plus prudent face aux marques très pâles. C'est le prix de la robustesse."></a>
  <figcaption>Les trois phases. L'erreur remonte entre la première et la deuxième : le réseau devient plus prudent face aux marques très pâles. C'est le prix de la robustesse.</figcaption>
</figure>

### Le mur de la réalité

Pourquoi trois phases ? Parce que la première donnait un résultat superbe, et trompeur. Sur les feuilles générées, le réseau était presque parfait (99 %). Sur les vraies photos, il inventait des marques sur **602 des 4 517 symboles vierges**. Il avait appris que tout ce qui n'est pas une impression parfaite est une marque : un pli, une poussière, une tache de toner.

<figure>
  <a href="{{ site.baseurl }}/images/t2b/mark_gap.svg"><img src="{{ site.baseurl }}/images/t2b/mark_gap.svg" alt="Le passage du synthétique au réel. À gauche, les marques inventées sur de vraies photos ; à droite, les marques manquées."></a>
  <figcaption>Le passage du synthétique au réel. À gauche, les marques inventées sur de vraies photos ; à droite, les marques manquées.</figcaption>
</figure>

Se montrer plus sévère ne suffit pas : il reste 349 fausses marques. Ce sont les dégradations de la phase 2 qui règlent le problème : on tombe à 11, puis à 0 avec le réglage final. Le réseau n'a pourtant jamais vu une vraie photo pendant son entraînement.

### Mieux vaut rater qu'inventer

Le réseau donne un score entre 0 et 1. À partir de combien dit-on « marqué » ? Xavier a tranché : mieux vaut rater un trait très pâle qu'inventer une marque. Le seuil est donc réglé pour inventer au plus une marque sur 10 000 symboles vierges, mesuré sur des feuilles générées. Il vaut 0,909.

<figure>
  <a href="{{ site.baseurl }}/images/t2b/mark_threshold.svg"><img src="{{ site.baseurl }}/images/t2b/mark_threshold.svg" alt="À gauche, les scores des symboles vierges et marqués. À droite, le compromis : moins on invente de marques, plus on en manque."></a>
  <figcaption>À gauche, les scores des symboles vierges et marqués. À droite, le compromis : moins on invente de marques, plus on en manque.</figcaption>
</figure>

Conséquence logique : ce que le réseau rate, ce sont surtout les marques que l'œil peine à voir.

<figure class="narrow">
  <a href="{{ site.baseurl }}/images/t2b/mark_visibility.svg"><img src="{{ site.baseurl }}/images/t2b/mark_visibility.svg" alt="Part des marques retrouvées selon leur contraste. Au-dessus de 70 niveaux sur 255, 99,5 % sont retrouvées ; en dessous de 10, presque aucune."></a>
  <figcaption>Part des marques retrouvées selon leur contraste. Au-dessus de 70 niveaux sur 255, 99,5 % sont retrouvées ; en dessous de 10, presque aucune.</figcaption>
</figure>

## Le résultat final

Pour comparer l'ancienne version et la nouvelle, on a dessiné 5 458 marques par ordinateur sur les cinq vraies photos. Les règles manuelles en retrouvaient 68,4 %. Avec le réseau, on passe à **98,0 %**, avec 2 marques inventées sur 8 093 symboles vierges. Le crayon progresse le plus : de 4,6 % à 91,1 % pour les traits, de 0 à 98,8 % pour les cercles.

<figure>
  <a href="{{ site.baseurl }}/images/t2b/mark_before_after.svg"><img src="{{ site.baseurl }}/images/t2b/mark_before_after.svg" alt="Marques retrouvées par le système complet, avant et après, selon le geste et l'outil."></a>
  <figcaption>Marques retrouvées par le système complet, avant et après, selon le geste et l'outil.</figcaption>
</figure>

Restait la vraie question : **la correction finale est-elle juste ?** On a généré 34 feuilles avec la même mise en page que le vrai test (40 lignes, 25 colonnes, carrés alignés), et comparé chaque case à la bonne réponse.

| Correction case par case | Résultat |
|---|---|
| Grille complète retrouvée | 30 feuilles sur 34 |
| Verdict juste (sur ces 30 feuilles) | **98,1 %** des 30 000 cases |
| Symbole bien lu (type et direction) | 98,4 % |
| Marques retrouvées | 95,2 % |
| Marques inventées | 54 sur 25 069 symboles vierges |

<figure>
  <a href="{{ site.baseurl }}/images/t2b/result.jpg"><img src="{{ site.baseurl }}/images/t2b/result.jpg" alt="Une feuille générée, sa correction, et un détail. Vert : correct. Rouge : marqué à tort. Bleu : cible oubliée. Sur cette feuille, 999 verdicts sur 1 000 sont justes."></a>
  <figcaption>Une feuille générée, sa correction, et un détail. Vert : correct. Rouge : marqué à tort. Bleu : cible oubliée. Sur cette feuille, 999 verdicts sur 1 000 sont justes.</figcaption>
</figure>

Le système est écrit en Rust et embarque les deux réseaux. Une analyse complète prend entre 0,6 et 1,6 seconde sur quatre cœurs, selon le moteur de calcul utilisé.

## Ce qui ne marche pas encore

- **Les plis francs.** Les 4 grilles manquées viennent de feuilles nettement pliées. Le système s'en aperçoit, mais ne peut pas les corriger : il faut aplatir la feuille et reprendre la photo.
- **Le crayon très pâle.** Sur les feuilles marquées au crayon, une marque sur cinq est manquée.
- **Le stylo par-dessus la barre.** Un trait peut cacher la barre et fausser la lecture de la direction.
- **Le surligneur qui déborde** sur le voisin : c'est la cause de la plupart des marques inventées.

Il y a aussi ce qu'on n'a pas pu vérifier. **Aucune feuille réellement barrée ou entourée à la main n'a été testée** : les cinq vraies photos ne contiennent que du surligneur (483 marques, toutes retrouvées, aucune inventée). Et ces photos ont servi à repérer les défauts à corriger, elles ne sont donc pas un juge totalement neutre. Enfin, ce n'est pas une validation clinique : on a comparé des cases, pas des scores à ceux de professionnels.

## Ce qu'on en retient

1. **Des données fabriquées peuvent suffire**, à condition d'imiter les défauts du réel et pas seulement son apparence.
2. **Il faut se méfier du corrigé autant que de l'élève.** Une partie des « erreurs » du détecteur étaient des erreurs d'étiquettes.
3. **Cinq vraies photos nous en ont appris plus que des milliers de fausses** sur ce qui clochait.
4. **Un réseau n'est pas toujours la réponse.** Pour la grille et la barre, un peu de géométrie fait mieux et s'explique.

La suite : rendre la grille plus solide face aux plis, tester de vraies feuilles barrées au stylo, et comparer les scores à ceux de correcteurs humains.

## Fiche technique

| | Détecteur | Classifieur de marques |
|---|---|---|
| Architecture | YOLO11n | TinyMarkNet (4 convolutions) |
| Paramètres | 2,6 millions | 48 356 |
| Entrée | feuille entière, environ 2 000 px | vignette 32 × 32 px, couleur |
| Point de départ | pré-entraîné sur COCO | de zéro |
| Entraînement | 8 époques, lots de 16 | 10 000 itérations, lots de 512 |
| Optimiseur | AdamW, pas 0,00167 | AdamW, pas maximal 0,006 puis 0,003 |
| Données | 2 000 feuilles, 984 716 symboles | 650 feuilles, 383 417 vignettes |
| Durée (4 cœurs) | 3 h 46 | 1 h |
| Seuil | 0,19 (meilleur équilibre) | 0,909 (au plus 1 marque inventée pour 10 000) |

Les intervalles de confiance, la méthode complète et les références sont dans [la publication]({{ site.baseurl }}/files/t2b/t2b-paper.pdf).

## Qui a fait quoi

**Xavier Tolza** a encadré le projet : l'idée, le découpage en étapes, le générateur de départ et ses réglages, les photos, la règle « mieux vaut rater qu'inventer », la relecture et la fusion du code.

**Claude**, l'IA d'Anthropic, a fait la plus grande partie du reste : programmation, entraînements, expériences, analyses, figures, rédaction de la publication et de cet article. Plusieurs versions se sont relayées. Claude Opus 5.5 a travaillé sur le détecteur, la grille et la lecture des symboles, Claude Sonnet 5.5 sur l'image de résultat. Claude Opus 5.6 a conçu le classifieur de marques, l'a intégré et a tout rédigé. La première version du générateur a été écrite avec l'agent OpenHands.

## Référence

R. Zazzo et M. Stambak, *Le test des deux barrages. Une épreuve de pointillage*, 2<sup>e</sup> éd., Delachaux et Niestlé, Neuchâtel, 1964. Les autres références sont dans la publication.
