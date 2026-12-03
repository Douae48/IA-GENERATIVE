"""Préparation du manifeste automatique, sans indexation ni génération de vecteurs."""
from pathlib import Path
import json
import re
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
TEXT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


def clean(text, page=None):
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    if page is not None:
        text = re.sub(r'\n[ \t]*' + str(page) + r'[ \t]*\n?$', '', text.rstrip())
    return re.sub(r'\n{3,}', '\n\n', re.sub(r'[ \t]+', ' ', text)).strip()


def preprocess(manifest, root=ROOT):
    from transformers import AutoTokenizer
    from llama_index.core.node_parser import SentenceSplitter
    root = Path(root).resolve()
    manifest = Path(manifest).resolve()
    records = json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(records, list) or not records:
        raise ValueError('Manifeste vide ou invalide')
    if len({r['id'] for r in records}) != len(records) or len({r['document_id'] for r in records}) != 1:
        raise ValueError('Identifiants dupliqués ou documents mélangés')
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)
    def tokens(s):
        return tokenizer.encode(s, add_special_tokens=False, truncation=False, verbose=False)
    splitter = SentenceSplitter(chunk_size=220, chunk_overlap=40, tokenizer=tokens)
    units, visual = [], []
    for r in records:
        kind = r['modality']
        if kind not in ('text', 'image', 'table') or r['page'] < 1:
            raise ValueError(f"Métadonnées invalides : {r['id']}")
        if kind in ('image', 'table'):
            path = (root / r['path']).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f'Visuel inaccessible : {path}')
            visual.append(r.copy())
        content = clean(r['text'], r['page'] if kind == 'text' else None)
        representation = {'text':'page_text','table':'table_raw_text','image':'original_caption'}[kind]
        if kind == 'text' and len(content.split()) < 12 and not content.endswith(('.', '?', '!')):
            # Preserve short fragments; flag them rather than silently dropping evidence.
            r = {**r, 'fragment_warning': True}
        if not content:
            continue
        for i, chunk in enumerate(splitter.split_text(content)):
            if not chunk.strip():
                continue
            if len(tokens(chunk)) > 254:
                raise ValueError(f"Chunk trop long : {r['id']}")
            units.append({**r, 'parent_id':r['id'], 'id':f"{r['id']}-{representation}-{i}", 'text':chunk, 'representation':representation, 'chunk_index':i})
    if not units:
        raise ValueError('Aucun passage textuel exploitable')
    out = manifest.parent
    for name, data in [('prepared_text.json', units), ('prepared_visual.json', visual)]:
        (out/name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Passages préparés :', dict(Counter(r['modality'] for r in units)))
    print('Visuels préparés :', dict(Counter(r['modality'] for r in visual)))
    print('Taille maximale en tokens :', max(len(tokens(r['text'])) for r in units))
    print('Export :', out)
    return units, visual


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    preprocess(args.manifest)
