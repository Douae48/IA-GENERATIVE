from pathlib import Path
import hashlib
from threading import RLock
from .preprocessing import ROOT, preprocess
from .extraction import extract_pdf
from .embeddings import embed
from .database import index
LOCK=RLock()
def ingest(data, filename, progress=print):
    if not data.startswith(b'%PDF-') or len(data)>50*1024*1024: raise ValueError('PDF invalide ou supérieur à 50 Mo')
    doc_id=hashlib.sha256(data).hexdigest()
    folder=ROOT/'data/pdfs'/doc_id
    folder.mkdir(parents=True,exist_ok=True)
    pdf=folder/Path(filename.replace('\\','/')).name
    with LOCK:
        pdf.write_bytes(data)
        progress('Extraction'); extract_pdf(pdf)
        out=ROOT/'data/processed'/doc_id[:12]/'automatic'
        progress('Prétraitement'); preprocess(out/'extraction.json')
        progress('Embeddings'); embed(out)
        progress('Indexation'); return index(out)
if __name__=='__main__':
    import sys
    p=Path(sys.argv[1]); print(ingest(p.read_bytes(),p.name))
