# MAINTiDOC — Projet intégrateur

[Installation et étapes 1–2](docs/MAINTIDOC.md) · [Workflow, Telegram, évaluation et démonstration](docs/INTEGRATION.md)

L’application intégrée utilise maintidoc_ui.py et src.maintidoc. Les instructions ci-dessous concernent le prototype initial.

# MAINTiDOC — Partie I
Copier src/ et app.py dans le projet existant après sauvegarde. Garder .env, uv.lock, docker-compose.yml et data/. Ne pas supprimer le volume Docker.

## Tests progressifs (PowerShell)
```powershell
docker compose up -d
ollama list
uv run python -m src.embeddings "data/processed/d87d482d5ae7/automatic"
uv run python -m src.pipeline "data/pdfs/NOUVEAU.pdf"
uv run streamlit run app.py
```
Si Ollama est arrêté : `ollama serve` dans un terminal séparé. Pour indexer les embeddings automatiques de l'article initial : `uv run python -m src.database "data/processed/d87d482d5ae7/automatic"` (remplace seulement l'index de cet article, après réussite de la transaction). Facultatif : conserver l'ancien index pour la démonstration initiale.

Dans Streamlit importer un PDF, cliquer Indexer, sélectionner le document, poser une question. Vérifier les sources et la trace. Tester deux PDF différents et une question hors corpus. Les descriptions BLIP sont non vérifiées et exclues des preuves finales. L'agent sélectionne les outils avec Qwen, puis complète par du texte. Les citations sont contrôlées formellement, pas sémantiquement. Pas d'OCR, pas de compréhension directe des pixels par Qwen. Extraction de tableaux et schémas heuristique. Prototype local mono-utilisateur, pas de gestion des droits. Les modèles et services doivent être testés sur la machine cible.
