"""Build the additional calibration certificates, keeping discovery and verification separate."""
from itertools import combinations

import networkx as nx
from common import check, save, freeze
from stronger import base,F,TESTS,inputs,eligible,margin,bound


def construct(rows,target):
    graphs = {t:nx.Graph() for t in TESTS}
    for i,j in combinations(rows,2):
        x,y = rows[i],rows[j]
        if not eligible(x,y,target):
            continue
        for t in TESTS:
            if margin(x,y,target,t)>0:
                graphs[t].add_edge(i,j)
    return {t:sorted(sorted(pair) for pair in nx.max_weight_matching(g,maxcardinality=True))
            for t,g in graphs.items()}


def main():
    check(F/'inputs.sha256')
    proofs,stats = {},{}
    for bank in base['BANKS']:
        rows = inputs(bank)
        proofs[bank] = {}
        stats[bank] = {}
        for target in base['TARGETS']:
            p = construct(rows,target)
            proofs[bank][target] = p
            stats[bank][target] = {t:bound(rows,target,t,edges) for t,edges in p.items()}
    save(F/'robust-pairs.json',proofs,True)
    save(F/'robust-bounds.json',stats)
    freeze(F/'extension.sha256',[F/'inputs.sha256',F/'stronger.py',F/'extend.py',
                                 F/'robust-pairs.json',F/'robust-bounds.json'])


if __name__=='__main__':
    main()
