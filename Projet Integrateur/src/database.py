"""Indexation transactionnelle, remplacement limité au document importé."""
from pathlib import Path
import json, os
import numpy as np
import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from pgvector.psycopg import register_vector
from dotenv import load_dotenv
from .preprocessing import ROOT, TEXT_MODEL
from .embeddings import CLIP_MODEL

def connect():
    load_dotenv(ROOT/'.env',override=True)
    conn=psycopg.connect(host=os.getenv('POSTGRES_HOST','localhost'),port=int(os.getenv('POSTGRES_PORT','5433')),dbname=os.getenv('POSTGRES_DB','maintidoc'),user=os.getenv('POSTGRES_USER','maintidoc'),password=os.environ['POSTGRES_PASSWORD'],connect_timeout=10)
    try: register_vector(conn)
    except Exception: conn.close(); raise
    return conn

def list_documents():
    with connect() as conn:
        rows=conn.execute('SELECT document_id,min(source),count(*) FROM text_embeddings WHERE model=%s GROUP BY document_id ORDER BY min(source)',(TEXT_MODEL,)).fetchall()
    return [dict(document_id=d,source=s,text_count=n) for d,s,n in rows]

def index(folder):
    folder=Path(folder)
    specs=[]
    for key,dim,model in [('text',384,TEXT_MODEL),('visual',512,CLIP_MODEL)]:
        rows=json.loads((folder/f'{key}_metadata.json').read_text(encoding='utf-8'))
        vectors=np.load(folder/f'{key}_vectors.npy',allow_pickle=False)
        if vectors.shape!=(len(rows),dim) or not np.isfinite(vectors).all() or len({r['id'] for r in rows})!=len(rows): raise ValueError('Données invalides')
        specs.append((key+'_embeddings',rows,vectors,dim,model))
    ids={r['document_id'] for _,rows,*_ in specs for r in rows}
    if len(ids)!=1 or not specs[0][1]: raise ValueError('Document vide ou mélangé')
    doc_id=ids.pop()
    with connect() as conn:
        conn.execute('SELECT pg_advisory_xact_lock(hashtext(%s)::bigint)',(doc_id,))
        for table,rows,vectors,dim,model in specs:
            t=sql.Identifier(table)
            conn.execute(sql.SQL('CREATE TABLE IF NOT EXISTS {} (id TEXT PRIMARY KEY, document_id TEXT NOT NULL, source TEXT NOT NULL, page INTEGER NOT NULL CHECK(page>=1), modality TEXT NOT NULL, content TEXT NOT NULL, image_path TEXT, model TEXT NOT NULL, metadata JSONB NOT NULL, embedding vector({}) NOT NULL)').format(t,sql.Literal(dim)))
            conn.execute(sql.SQL('DELETE FROM {} WHERE document_id=%s').format(t),(doc_id,))
            with conn.cursor() as cur:
                cur.executemany(sql.SQL('INSERT INTO {} (id,document_id,source,page,modality,content,image_path,model,metadata,embedding) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)').format(t),[(r['id'],doc_id,r['source'],r['page'],r['modality'],r['text'],r.get('path'),model,Jsonb(r),v.astype('float32')) for r,v in zip(rows,vectors)])
            print(table,len(rows))
    return doc_id
if __name__=='__main__':
    import sys
    print(index(sys.argv[1]))
