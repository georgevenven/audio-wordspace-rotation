"""Descriptive post hoc analysis of minority calls at finer graph resolutions. No LLM scoring."""
import sys,json
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from topology import graph,nx
from evaluate import csvread
def main():
    out={}
    for k,q in [('perch',2.),('song',3.6)]:
        paths,cos,nb,adj,g=graph(k)
        partitions=[]
        for factor in [1,2,4]:
            comm=nx.community.louvain_communities(g,resolution=q*factor,seed=7845)
            partitions.append([sorted(c) for c in comm])
        assert len(partitions[0])==27
        records={r['path']:r['bio_class'] for r in csvread(ROOT/'scored.csv') if r['shown']=='0'}
        results=[]
        for i,groups in enumerate(partitions):
            counts=[Counter(records[paths[j]] for j in c if paths[j] in records) for c in groups]
            modes=[x.most_common(1)[0] for x in counts if x]
            n=sum(sum(x.values()) for x in counts)
            d=dict(resolution=q*2**i,communities=len(groups),files=n,largest_share=sum(n for c,n in modes)/n,
                mammal_majority=sum(x['Mammalia']*2>sum(x.values()) for x in counts),
                mammals_in_majority=sum(x['Mammalia'] for x in counts if x['Mammalia']*2>sum(x.values())),
                mammals=sum(x['Mammalia'] for x in counts))
            print(k,d,flush=True)
            results.append(d)
        out[k]=results
    (ROOT/'resolution.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
