# MAINTiDOC — étapes 1 et 2

Références utilisées : feuille de route p. 2–3 et support de cours de 154 pages (découpage, représentations texte et image, fusion). La feuille de route fixe les choix de modèles et de stockage pour cette version.

## Audit du prototype

Les notebooks 01–06 et app.py restent disponibles. PyMuPDF, les représentations de tableaux et images, la fusion et les citations constituent une base utile. MiniLM, pgvector et une sélection de document dans l’interface ne remplissent pas à eux seuls les critères BGE-M3, Qdrant et autorisations serveur. Le corpus local contient un manuel Grundfos KPL/KWM en plusieurs exemplaires et un article de recherche. Il manque un corpus autorisé de 30–50 documents sur deux familles, avec révisions et droits confirmés.

## Lancement depuis la racine sous PowerShell

Installer Ollama et préparer les modèles qwen2.5:3b et qwen2.5vl:7b ou définir LLM et VLM. Les pages sans texte nécessitent Tesseract et ses données linguistiques. Les encodeurs sont téléchargés au premier lancement. La première indexation peut être coûteuse sur CPU.

~~~powershell
uv sync
$manual = Get-ChildItem data/pdfs -Recurse -Filter Grundfos_Maintenance.pdf | Select-Object -First 1
$entry = @{path=$manual.FullName;version='copie-locale';family='pompes';roles=@('tech')}
[IO.File]::WriteAllText("$PWD/data/processed/catalogue.json",(ConvertTo-Json -InputObject @($entry)))
$env:INDEX_VERSION='v1'
.venv/Scripts/python.exe -m src.maintidoc data/processed/catalogue.json
$secret = [guid]::NewGuid().ToString()
$env:MAINTIDOC_KEYS = (@{$secret='tech'} | ConvertTo-Json -Compress)
$secret
.venv/Scripts/python.exe -m uvicorn src.maintidoc:app
~~~

Dans un second terminal, lancer `.venv/Scripts/streamlit.exe run maintidoc_ui.py` et entrer la clé affichée localement. Réserver cette démonstration à la machine locale. Chaque entrée du catalogue doit être autorisée et avoir un nom de fichier unique. Après modification des droits, arrêter le serveur, reconstruire dans une nouvelle INDEX_VERSION et relancer avec cette version. Utiliser un seul processus pour Qdrant local.

Le serveur associe la clé au rôle et filtre chaque recherche Qdrant avant fusion RRF. Les figures sont indexées sous forme de pages illustrées, sans segmentation individuelle. Le texte multilingue CLIP interroge les représentations visuelles CLIP ViT-B/32. Le VLM fournit des observations et le reranker classe les passages. Les indices de citation sont contrôlés côté serveur. La pertinence des extraits et la fidélité de chaque affirmation restent à vérifier humainement.

## Adaptation

~~~powershell
.venv/Scripts/python.exe -m src.tune --pilot data/processed/pilot-v2
.venv/Scripts/python.exe -m src.tune annotations.jsonl data/processed/reranker-v1
$env:RERANKER='data/processed/reranker-v1'
~~~

Définir RERANKER avant le démarrage du serveur. Sans variable, le modèle mMARCO initial est utilisé. La valeur off désactive le reclassement. Chaque destination doit être nouvelle.

Pour la comparaison finale, conserver les candidats dans l’ordre réel de retrieve, avec au moins dix passages par requête. Séparer les documents d’entraînement et de test avant annotation. Faire vérifier chaque pertinence par un annotateur. Exemple abrégé de structure JSONL à compléter pour atteindre 800 à 1 500 paires.

~~~json
{"query":"Où trouver les conditions de stockage ?","split":"train","verified":false,"candidates":[{"id":"Grundfos:p4","text":"3.2 Storing the pump","label":1},{"id":"Grundfos:p7","text":"6.2 Special tools","label":0}]}
~~~

Utiliser train et test. Le script adapte uniquement le classifieur sur une époque avec une perte de classement par liste et sauvegarde les poids, le tokenizer et metrics.json. Le pilote utilise 6 questions, 18 paires, pages 3–5 puis 6–8. Son ordre initial est celui des pages. Trois candidats et trois questions de test ne permettent aucune conclusion sur le gain en conditions réelles.

## Vérification

La commande `.venv/Scripts/python.exe -m unittest discover -s tests -v` a réussi les cinq tests. FastAPI refuse une requête sans clé et ignore le rôle fourni dans le corps. Qdrant en mémoire filtre les résultats texte et image et les citations sont comparées au PDF de 66 pages avec vecteurs simulés. Le calcul des métriques est vérifié sur un exemple connu. Le parcours complet avec BGE-M3, CLIP multilingue, Ollama, OCR et photo reste à valider.
