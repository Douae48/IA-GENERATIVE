"""Vectorisation CPU séquentielle, compatible avec le notebook 02."""
from pathlib import Path
import json, gc
import numpy as np
from .preprocessing import TEXT_MODEL, ROOT
CLIP_MODEL = 'sentence-transformers/clip-ViT-B-32'
BLIP_MODEL = 'Salesforce/blip-image-captioning-base'

def embed(folder, root=ROOT):
    from sentence_transformers import SentenceTransformer
    from transformers import BlipProcessor, BlipForConditionalGeneration
    from PIL import Image
    import torch
    folder, root = Path(folder), Path(root).resolve()
    units = json.loads((folder/'prepared_text.json').read_text(encoding='utf-8'))
    visuals = json.loads((folder/'prepared_visual.json').read_text(encoding='utf-8'))
    def image(r):
        p = (root/r['path']).resolve()
        if not p.is_relative_to(root/'data'): raise ValueError('Chemin visuel invalide')
        with Image.open(p) as im: return im.convert('RGB')
    descriptions = []
    if any(r['modality']=='image' for r in visuals):
        processor = BlipProcessor.from_pretrained(BLIP_MODEL)
        model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL).to('cpu').eval()
        for r in visuals:
            if r['modality'] != 'image': continue
            with torch.inference_mode():
                output = model.generate(**processor(images=image(r),return_tensors='pt'),max_new_tokens=40)
            desc = processor.decode(output[0],skip_special_tokens=True)
            descriptions.append({'id':r['id'],'generated_description':desc,'status':'unverified'})
            if desc.strip(): units.append({**r,'id':r['id']+'-blip','parent_id':r['id'],'representation':'generated_description','description_status':'unverified','text':desc})
        del model, processor
        gc.collect()
    model = SentenceTransformer(TEXT_MODEL,device='cpu')
    for r in units:
        if len(model.tokenizer.encode(r['text'],add_special_tokens=True,truncation=False)) > model.max_seq_length: raise ValueError('Chunk trop long : '+r['id'])
    tv = model.encode([r['text'] for r in units],batch_size=8,normalize_embeddings=True,convert_to_numpy=True).astype('float32')
    del model
    gc.collect()
    vv = np.empty((0,512),dtype='float32')
    if visuals:
        model = SentenceTransformer(CLIP_MODEL,device='cpu')
        vv = np.asarray([model.encode([image(r)],normalize_embeddings=True,convert_to_numpy=True)[0] for r in visuals],dtype='float32')
        del model
        gc.collect()
    for rows,v,dim in [(units,tv,384),(visuals,vv,512)]:
        if v.shape != (len(rows),dim) or not np.isfinite(v).all() or not np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-4): raise ValueError('Vecteurs invalides')
    for name,rows in [('text_metadata',units),('visual_metadata',visuals),('image_descriptions',descriptions)]:
        (folder/(name+'.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    np.save(folder/'text_vectors.npy',tv,allow_pickle=False)
    np.save(folder/'visual_vectors.npy',vv,allow_pickle=False)
    config=dict(text_model=TEXT_MODEL,visual_model=CLIP_MODEL,caption_model=BLIP_MODEL,text_count=len(units),visual_count=len(visuals))
    (folder/'embedding_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print('Texte :',tv.shape,'Visuel :',vv.shape)
    return config
if __name__=='__main__':
    import sys
    embed(sys.argv[1])
