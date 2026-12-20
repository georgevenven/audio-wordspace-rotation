"""Frozen CLAP with one common list of competing sound descriptions. No dataset labels."""
from pathlib import Path
import sys, os, json
import numpy as np
import torch
import librosa
from transformers import ClapModel,ClapProcessor
ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'beans_presence'
sys.path.insert(0,str(ROOT.parent/'beans_alignment'))
from anchors import load
REV='8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a'
MODEL='laion/clap-htsat-unfused'
CATEGORIES={
'bird':['a bird singing','birds chirping and tweeting','a wild bird calling','a bird squawking or cawing'],
'amphibian':['a frog croaking','frogs calling in a pond','a toad trilling','a chorus of tree frogs peeping'],
'insect':['crickets chirping','insects buzzing','cicadas singing','grasshoppers making a rattling sound'],
'mammal':['a mammal calling','bats squeaking','an animal barking or growling','a mammal howling'],
'ambient':['wind blowing in trees','water flowing in a stream','rain and thunder','quiet outdoor background noise']}
def unit(x):return torch.nn.functional.normalize(x,dim=-1)
def records():
    out=[]
    for folder,panel in [(DATA,'pilot'),(DATA/'transfer','transfer')]:
        for r in json.loads((folder/'manifest.json').read_text()):
            out.append((r['id'],r['task'],panel,folder/'cache'/Path(r['path']).name))
    return out
def text_inputs():
    return [f'A field recording of {phrase}.' for group in CATEGORIES.values() for phrase in group]
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    np.random.seed(184)
    torch.manual_seed(184)
    net=ClapModel.from_pretrained(MODEL,local_files_only=True,revision=REV,use_safetensors=False).eval().cuda()
    proc=ClapProcessor.from_pretrained(MODEL,local_files_only=True,revision=REV)
    h=proc(text=text_inputs(),return_tensors='pt',padding=True)
    tx=unit(net.get_text_features(**{k:v.cuda() for k,v in h.items()}))
    means=unit(tx.reshape(5,4,-1).mean(dim=1))
    rows=records()
    aud=[]; silence=[]
    for j in range(0,len(rows),16):
        audio=[]
        for key,task,panel,p in rows[j:j+16]:
            y=load(p)
            silence.append(not np.any(y))
            audio.append(librosa.resample(y,orig_sr=16000,target_sr=48000)[:480000])
        inp=proc(audios=audio, sampling_rate=48000,return_tensors='pt')
        aud.append(unit(net.get_audio_features(**{k:v.cuda() for k,v in inp.items()})))
        if (j+16)%80==0:print(j+16,'embedded',flush=True)
    emb=torch.cat(aud,dim=0)
    assert emb.shape[0]==len(rows) and torch.isfinite(emb).all()
    np.savez(ROOT/'blind_clap.npz',ids=[r[0] for r in rows],panels=[r[2] for r in rows],tasks=[r[1] for r in rows],
             sil=np.array(silence),scores=(emb@means.T).cpu().numpy(),individual=(emb@tx.T).cpu().numpy(),
             texts=text_inputs(),categories=list(CATEGORIES),embeddings=emb.cpu().numpy())
if __name__=='__main__':main()
