"""Extraction PDF générique. Aucun accès à PostgreSQL, aucun modèle chargé."""
from pathlib import Path
import hashlib
import json
import csv
import re
import pymupdf as fitz

ROOT = Path(__file__).resolve().parent.parent


def extract_pdf(pdf_path, root=ROOT):
    from llama_index.readers.file import PDFReader
    root = Path(root).resolve()
    pdf = Path(pdf_path).resolve()
    doc_id = hashlib.sha256(pdf.read_bytes()).hexdigest()
    # Ne pas écraser le manifeste historique du notebook 01.
    out = root / 'data' / 'processed' / doc_id[:12] / 'automatic'
    out.mkdir(parents=True, exist_ok=True)
    records = []
    pages = PDFReader().load_data(file=pdf)

    def add(kind, page, text, suffix, **extra):
        records.append(dict(id=f'{doc_id[:12]}-{kind}-{page}-{suffix}',
                            document_id=doc_id, source=pdf.name, page=page,
                            modality=kind, text=text, **extra))

    def crop(page, rect, name):
        path = out / (name + '.png')
        page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=rect, alpha=False).save(path)
        return path.relative_to(root).as_posix()

    with fitz.open(pdf) as doc:
        if len(pages) != len(doc):
            raise ValueError('Nombre de pages LlamaIndex incohérent')
        for i, page in enumerate(doc):
            n = i + 1
            text = pages[i].text.strip()
            # Supprimer uniquement le numéro de page isolé en fin de texte.
            text = re.sub(r'\n\s*' + str(n) + r'\s*$', '', text).strip()
            if text:
                add('text', n, text, 'page')
            tables = []
            for j, table in enumerate(page.find_tables().tables, 1):
                rect = fitz.Rect(table.bbox) & page.rect
                rows = table.extract()
                if rect.is_empty or len(rows) < 2 or table.col_count < 2:
                    continue
                name = f'p{n}-table-{j}'
                csv_path = out / (name + '.csv')
                with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
                    csv.writer(f).writerows(rows)
                content = '\n'.join(' | '.join(str(v if v is not None else '') for v in row) for row in rows)
                add('table', n, content, j, path=crop(page, rect, name),
                    bbox=list(rect), csv_candidates=[csv_path.relative_to(root).as_posix()],
                    structured_status='needs_review', merged_cell_warning=any('\n' in str(v or '') for row in rows for v in row))
                tables.append(rect)
            blocks = page.get_text('blocks')
            captions = [(fitz.Rect(b[:4]), b[4].strip()) for b in blocks
                        if b[6] == 0 and re.match(r'^(figure|fig\.|schéma)\s*\d+', b[4].strip(), re.I)]
            candidates = []
            for info in page.get_image_info():
                rect = fitz.Rect(info['bbox']) & page.rect
                if rect.width >= 40 and rect.height >= 40:
                    candidates.append((rect, 'embedded_image'))
            # Regrouper les tracés vectoriels proches (heuristique, pas une segmentation sémantique).
            for rect in page.cluster_drawings(x_tolerance=15, y_tolerance=15):
                rect = fitz.Rect(rect) & page.rect
                if rect.width >= 60 and rect.height >= 60:
                    candidates.append((rect, 'vector_candidate'))
            accepted = []
            for rect, origin in sorted(candidates, key=lambda item: -item[0].get_area()):
                if any((rect & t).get_area() / rect.get_area() > .5 for t in tables + accepted):
                    continue
                nearby = [(c.y0-rect.y1, s) for c,s in captions
                          if -5 <= c.y0-rect.y1 <= 80 and (c.x0 < rect.x1 and c.x1 > rect.x0)]
                caption = min(nearby, default=(0, f'Visuel détecté page {n}'))[1]
                j = len(accepted)+1
                add('image', n, caption, j, path=crop(page, rect, f'p{n}-image-{j}'),
                    bbox=list(rect), description_status='caption_only' if nearby else 'no_caption',
                    extraction_method=origin)
                accepted.append(rect)
    if not records:
        raise ValueError('Aucun contenu extrait : OCR éventuellement nécessaire.')
    manifest = out / 'extraction.json'
    manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest, records


if __name__ == '__main__':
    import argparse
    from collections import Counter
    parser = argparse.ArgumentParser()
    parser.add_argument('pdf', type=Path)
    args = parser.parse_args()
    manifest, records = extract_pdf(args.pdf)
    print('Modalités :', dict(Counter(r['modality'] for r in records)))
    print('Manifest :', manifest)
