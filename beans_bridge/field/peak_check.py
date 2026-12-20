"""Calibration diagnostics on artificial inputs and a small unlabelled sample."""
from base import *
from scipy.ndimage import gaussian_filter1d


def scores(v,hz):
    h=v-.85*gaussian_filter1d(v,5.,axis=1)
    h=gaussian_filter1d(h,2.6,axis=0)
    h-=np.median(h,axis=0)
    sigma=np.median(np.abs(h),axis=0)*1.4826
    scale=.6*sigma+.4*np.median(sigma)
    z=h/np.maximum(.0002,scale)
    return h,z


def run(mode):
    with np.load(ROOT/('cache/field-'+mode+'.npz')) as d:
        hz=d['hz']
        keep=(hz>1050)&(hz<1880)
        results=[]
        for v in d['activation'].astype('f'):
            a,b=scores(v,hz)
            strength=b[:,keep].max(1)
            fixed=a[:,keep].max(1)
            results.append([np.percentile(strength,95),strength.max(),(strength>3.).sum(),(strength>4.).sum(),
                            np.percentile(fixed,95),fixed.max()])
    results=np.array(results)
    for group in (['sample'] if mode=='test' else ['none','single','multiple','duet']):
        subset=results if mode=='test' else results[['none','single','multiple','duet'].index(group)::4]
        print(group,np.round(np.quantile(subset,[.1,.5,.9],axis=0),3))


if __name__=='__main__':
    run('pilot');run('test')
