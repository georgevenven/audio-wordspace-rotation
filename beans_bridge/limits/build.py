"""Construct small checkable witnesses with the blossom algorithm."""
from itertools import combinations
import networkx as nx
from common import check as verify, freeze, save, ROOT
from check import BANKS,TARGETS,F,examples,tension,report


def main():
    deps = [ROOT/'proof/export.sha256',ROOT/'question/scores.sha256',ROOT/'question/exchange.sha256']
    for p in deps:
        verify(p)
    pairs = {}
    bounds = {}
    for bank in BANKS:
        rows = examples(bank)
        pairs[bank] = {}
        bounds[bank] = {}
        for target in TARGETS:
            graph = nx.Graph()
            for i,j in combinations(rows,2):
                s,t = rows[i],rows[j]
                if (s[target]==t[target] or s['condition']!=t['condition'] or
                        not s['files'].isdisjoint(t['files'])):
                    continue
                if tension(s,t,target)>0:
                    graph.add_edge(i,j)
            edges = sorted(sorted(x) for x in nx.max_weight_matching(graph,maxcardinality=True))
            pairs[bank][target] = edges
            bounds[bank][target] = report(rows,edges,target)
            print(bank,target,graph.number_of_edges(),bounds[bank][target])
    save(F/'pairs.json',pairs)
    save(F/'bounds.json',bounds)
    freeze(F/'inputs.sha256',[*deps,F/'pairs.json',F/'bounds.json',F/'build.py',F/'check.py'])


if __name__=='__main__':
    main()
