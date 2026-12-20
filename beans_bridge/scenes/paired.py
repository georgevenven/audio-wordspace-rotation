"""Report format-wise mean accuracies with a joint recording bootstrap."""
from grade import *
def load_table(task):
    with (S/'reports'/(task+'.csv')).open() as fp:return list(csv.DictReader(fp))
def grouped():
    result={}
    for fmt in ['mcq','oe']:
        tasks=[t for t in T3 if t.endswith(fmt)]
        methods=['rank','perch','birdnet','rule','glimmer']+(['text'] if fmt=='mcq' else [])
        questions=[(i,r) for i,t in enumerate(tasks) for r in load_table(t)]
        matrix=np.zeros((len(questions),len(tasks),len(methods)+1))
        for i,(j,r) in enumerate(questions):
            for k,m in enumerate(methods):
                v=r[m]
                if fmt=='mcq':correct=v==r['gold']
                else:correct=official(r['id'],v,r['gold'],'species_name')['top1_accuracy']
                matrix[i,j,k]=float(correct)
            matrix[i,j,-1]=1.
        audio=[r['audio'] for _,r in questions]
        per=matrix.sum(0)
        scores=per[:,:-1]/per[:,[-1]]
        sample=boot_means(matrix.reshape(len(matrix),-1),audio,n=4999).reshape(-1,len(tasks),len(methods)+1)
        means=(sample[:,:,:-1]/sample[:,:,[-1]]).mean(1)
        g=methods.index('glimmer')
        saved=jread(S/'scores.json')
        stats={}
        for j,m in enumerate(methods):
            assert np.allclose(scores[:,j],[saved[t]['scores'][m]['score'] for t in tasks])
            stats[m]=dict(score=float(scores[:,j].mean()),ci95=interval(means[:,j]),lm_difference=float((scores[:,g]-scores[:,j]).mean()),
                          lm_diff_ci95=interval(means[:,g]-means[:,j]))
        result[fmt]=dict(unique=len(set(audio)),n=len(audio),scores=stats)
        print(fmt,len(set(audio)),{k:round(v['score'],4) for k,v in stats.items()})
    save(S/'macro.json',result)
if __name__=='__main__':grouped()
