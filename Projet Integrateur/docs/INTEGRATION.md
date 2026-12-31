# MAINTiDOC — mise en service et soutenance

## Architecture

Streamlit et Telegram utilisent les mêmes endpoints FastAPI. Le serveur associe une clé individuelle au rôle documentaire. Le rôle tech peut consulter le service de maintenance. La clé identifie également le propriétaire des brouillons, sa rotation change donc cette identité. Ne pas partager les clés. Le bot refuse les groupes et les comptes non associés.

Le chemin documentaire passe par PyMuPDF, Qdrant local, la fusion de rangs, le reranker puis Ollama. Le modèle ne possède aucun outil d’écriture. Les interactions de maintenance passent par un graphe LangGraph séparé, à transitions déterministes. Le serveur MCP de simulation communique par stdio et SQLite conserve l’état entre processus. L’historique est fictif pour P-001 et M-002.

| Action | Transition |
|---|---|
| history ou tickets | validation du rôle → outil MCP de lecture → fin |
| draft | validation → enregistrement pending → arrêt et affichage |
| cancel | propriétaire → cancelled → fin |
| approve | propriétaire et délai de 15 minutes → approved → create_ticket → open |

L’identifiant aléatoire du brouillon ne suffit pas à créer un ticket. Le serveur MCP vérifie le propriétaire, le statut et les trois champs exacts en transaction. La répétition d’une approbation restitue le même ticket. Les clés sont limitées à 20 requêtes par minute par processus. Déployer un seul serveur local. Protéger SQLite et les index au niveau du système de fichiers. Les textes des tickets sont persistants. Ne jamais utiliser de données sensibles pour la démo.

## Reproduire la démonstration

Depuis le dossier Projet Integrateur, avec Python 3.11 et uv. Les modèles et fichiers générés restent locaux. Les destinations d’entraînement et d’indexation doivent être nouvelles. Le téléchargement des poids demande plusieurs Go.

~~~powershell
uv sync --frozen
.venv/Scripts/python.exe -m src.demo
.venv/Scripts/python.exe -m src.tune data/processed/demo/pairs.jsonl data/processed/synthetic-v1
$env:INDEX_VERSION='demo1'
.venv/Scripts/python.exe -m src.maintidoc data/processed/demo/catalog.json
.venv/Scripts/python.exe -m src.evaluate
.venv/Scripts/python.exe -m unittest discover -s tests -v
~~~

Ne pas exécuter l’évaluation pendant que l’API utilise le même index. Le rapport de récupération est écrit dans data/processed/demo/retrieval.json. Pour exploiter le modèle adapté, définir RERANKER à data/processed/synthetic-v1 avant le lancement. Par défaut le modèle initial est conservé.

### Services Docker

~~~powershell
$secret = [guid]::NewGuid().ToString()
$env:MAINTIDOC_KEYS = (@{$secret='tech'} | ConvertTo-Json -Compress)
$secret
docker compose -f compose.maintidoc.yml up -d ollama
docker compose -f compose.maintidoc.yml exec ollama ollama pull qwen2.5:3b
docker compose -f compose.maintidoc.yml exec ollama ollama pull qwen2.5vl:3b
docker compose -f compose.maintidoc.yml up -d --build api web
~~~

Ouvrir http://127.0.0.1:8501 et saisir la clé. API interactive locale sur http://127.0.0.1:8000/docs. Si Ollama occupe déjà le port 11434, retirer la publication de ce port dans Compose. Le volume data contient le catalogue et l’index préparés sur l’hôte.

### Telegram facultatif pour la démo locale

Configurer TELEGRAM_TOKEN dans un environnement privé avec un jeton BotFather et TELEGRAM_KEYS avec un objet JSON associant chaque identifiant Telegram numérique sous forme de chaîne à sa clé individuelle déjà déclarée dans MAINTIDOC_KEYS. Ne jamais committer ces valeurs ni les transmettre dans le chat. Les photos et messages transitent par Telegram. N’utiliser que des exemples autorisés.

~~~powershell
docker compose -f compose.maintidoc.yml --profile telegram up -d --build bot
~~~

## Déroulé de soutenance

1. Montrer le catalogue et les deux familles fictives. Demander « Dans quelle zone se trouve P-001 ? » et vérifier la page 1 de P-001.pdf.
2. Envoyer une photo avec la légende /analyze Quel matériel est visible ? Montrer une clarification si les repères sont insuffisants.
3. Consulter /history P-001 puis /tickets P-001.
4. Envoyer /create_ticket P-001 | Observation | Repère à vérifier. Contrôler que le brouillon reste absent des tickets ouverts.
5. Utiliser /cancel suivi de la référence. Recréer le brouillon puis utiliser /approve suivi de sa référence deux fois. Montrer le ticket unique avec /tickets P-001. Ces actions sont également disponibles sur le Web.
6. Présenter les limites de l’évaluation. Le système ne commande aucune machine et ne garantit aucun diagnostic.

## Rapport expérimental

Les 30 PDF générés représentent 15 pompes et 15 moteurs fictifs. La règle de contrôle vérifie l’unicité du code attendu dans chaque liste. Les 20 premiers équipements servent à adapter le classifieur et les 10 autres au test. Il y a 600 paires d’entraînement et 300 de test, avec 30 questions de test et 10 candidats chacune. Aucune validation humaine de ce corpus n’est revendiquée.

| Classement sur listes synthétiques | nDCG@5 | MRR@10 |
|---|---:|---:|
| Ordre des identifiants | 0,2683 | 0,2453 |
| mMARCO initial | 1,0000 | 1,0000 |
| Classifieur adapté | 1,0000 | 1,0000 |

Le jeu est trop facile pour départager les modèles. L’ordre des identifiants ne mesure pas la fusion Qdrant. Résultats bruts dans synthetic-v1.json. Le pilote Grundfos est décrit dans MAINTIDOC.md. La validation finale nécessite des annotations métier, des questions non triviales et des photos réelles autorisées.

Huit tests automatisés réussis. La matrice de sécurité répète cinq contrôles sur 30 identifiants en 2,39 secondes lors du premier essai local. Elle couvre les instructions hostiles dans une description, le propriétaire, le contenu modifié, l’approbation et la répétition. Ce sont 150 contrôles de tickets, pas 150 dialogues multimodaux indépendants. Le test MCP en sous-processus a créé puis relu un ticket simulé. Les performances en charge, la fidélité des réponses générées et le parcours Telegram réel restent à mesurer.

## Recherche locale reproductible

Après génération du corpus et entraînement, exécuter `.venv/Scripts/python.exe -m src.evaluate --lexical`. Cette variante utilise TF-IDF sur des groupes de 3 à 5 caractères et Qdrant en mémoire. Elle compare les deux modèles sur les dix mêmes résultats par question. Les 30 questions de test ont retrouvé leur page au premier rang parmi 90 pages. Les trois configurations obtiennent 1,00 en nDCG@5 et MRR@10. La recherche seule prend 13,27 ms en médiane sur cette machine, hors reclassement et génération. Les identifiants distinctifs et les formulations répétitives rendent le test facile. Résultats dans lexical.json. Cette mesure ne représente ni BGE-M3 ni une recherche sur des photographies.

## Résultats du 31 décembre 2026

Index demo1 construit sur la machine de développement avec 90 vecteurs BGE-M3 et 90 vecteurs CLIP. La commande python -m src.evaluate a retrouvé la page attendue pour les 30 questions de test. La médiane de la recherche seule est de 543 ms. Les résultats sont dans retrieval.json.

| Configuration | nDCG@5 | MRR@10 |
|---|---:|---:|
| Fusion RRF | 0,7511 | 0,6667 |
| mMARCO initial | 1,0000 | 1,0000 |
| mMARCO adapté | 1,0000 | 1,0000 |

Le reclassement améliore les résultats sur ce corpus synthétique. Le fine-tuning ne montre aucun gain supplémentaire. Les 900 paires ont été contrôlées par règle, sans annotation métier indépendante.

La commande python -m src.scenarios a validé 150 requêtes HTTP simulées via FastAPI TestClient. Elle couvre 90 questions sur les fiches, 30 refus d’accès et 30 clarifications. La médiane de 25,93 ms correspond au mode local extractif, sans LLM. Détail dans scenarios.json. Ces tests sont distincts des contrôles de sécurité de SQLite. Le test Streamlit vérifie la reprise de Zone-00 et P-001.pdf page 1 dans le brouillon. Le bot est testé avec une connexion simulée. Ne pas utiliser de vrais secrets dans les tests.

Pour la démonstration hors ligne, exécuter .\demo.ps1 depuis la racine du projet. Pour utiliser le conteneur local sans générateur, définir PROFILE et MAINT_MODE à local avant la construction puis lancer les services api et web. Dans ce cas, générer au préalable les documents de simulation sur la machine hôte avec python -m src.demo. Le mode complet utilise les poids Hugging Face dans le volume models du conteneur, distinct du cache Windows.

Le support soutenance.html fonctionne sans réseau dans un navigateur. Les flèches permettent de passer entre les six vues. Le contrôle python -m src.smoke utilise une base SQLite temporaire. Il attend INDEX_VERSION=demo1 et les noms de modèles Ollama dans LLM et VLM. Il utilise un rendu de la première page de P-001 et ne démontre pas la reconnaissance de photos terrain.

## Parcours intégré vérifié sur CPU

Les fichiers de poids Qwen2.5 3B et Qwen2.5-VL 3B ont été vérifiés puis enregistrés localement dans Ollama sous les alias maintidoc-text et maintidoc-vision après interruption du téléchargement des métadonnées. Le lanceur multimodal détecte ces alias. Le test a utilisé LOW_MEMORY=1, quatre fils OpenMP et le reranker initial. Les temps incluent le chargement des modèles.

| Essai unique | Observation |
|---|---|
| Question texte sur P-001 | Zone-00, P-001.pdf page 1 en 153,99 s |
| Brouillon, deux approbations, consultation | un ticket ouvert dans la base temporaire |
| Même question et image P-001-demo.png | Zone-00, P-001.pdf page 1 en 419,31 s |

La référence était déjà dans la question. Ce test confirme le fonctionnement du parcours avec image jointe. Il ne mesure pas la capacité à identifier une machine à partir de la photo seule. Le modèle a ajouté des réserves superflues dans les champs de clarification. Prévoir le mode local pour une démonstration courte.

Neuf tests automatisés réussis. Le profil Docker local a retourné Zone-00 et P-001.pdf sur /ask. Le service Web a répondu ok sur /_stcore/health. Les deux services ont été arrêtés après vérification pour libérer les ports. La génération a été testée avec FastAPI sur Windows et Ollama dans Docker. Le profil Docker complet CPU reste à valider.
