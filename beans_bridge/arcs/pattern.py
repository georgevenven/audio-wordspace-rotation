"""Extract directional events and polyphony without assigning them to labels."""
from phase import *
from scipy.ndimage import maximum_filter1d


def qualify(planes,rates,background):
    best=planes.max(0)
    # A rise must outperform a horizontal or descending fit at a similar place and time.
    contrast=best-maximum_filter1d(background,11,axis=1)
    strength=best-.7*np.maximum(0,1.35-contrast)
    return strength,best,contrast,np.array(rates)[planes.argmax(0)]


def describe(arrays):
    strength,best,contrast,slope=arrays
    mask=(strength==maximum_filter(strength,size=(9,25)))&(best>=7)
    candidates=[]
    for i,j in np.argwhere(mask):
        candidates.append(dict(value=round(float(strength[i,j]),2),level=round(float(best[i,j]),2),
            margin=round(float(contrast[i,j]),2),time=round(float(i)*.05,2),hz=int(TARGET[j]),speed=int(slope[i,j])))
    return sorted(candidates,key=lambda x:-x['value'])[:8]


def multiple(activity,threshold):
    ridges=(activity>=threshold)&(activity==maximum_filter1d(activity,19,axis=1))
    high=np.max(np.where(ridges,TARGET,-10000),axis=1)
    low=np.min(np.where(ridges,TARGET,10000),axis=1)
    both=high-low>110
    any_tone=ridges.any(axis=1)
    return round(float(both.sum())*.05,2),round(float(any_tone.sum())*.05,2)


def run(x):
    z=analytic(x)
    # Use a bank at two time scales. The flat template comes first for background normalization.
    neutral=(0,-75,75)
    slow=response(z,neutral+FALLING+RISING,480,2)
    view=response(z,(0,-500,600)+BURST,240,1)
    a=len(neutral)
    b=a+len(FALLING)
    flat=slow[:a].max(0)
    down=slow[a:b].max(0)
    other=np.maximum(flat,down)
    steep=qualify(view[3:],BURST,view[:3].max(0))
    gradual=qualify(slow[b:],RISING,other)
    simultaneous,active=multiple(slow.max(0),10.)
    faint,weak=multiple(slow.max(0),8.75)
    return dict(rise=describe(gradual),steep=describe(steep),flat=round(float(flat.max()),2),
        descending=round(float(down.max()),2),active=active,overlap=simultaneous,
        weak=weak,faint=faint)


def basics(v):
    def top(name):
        return max([a['value'] for a in v[name]]+[0])
    return [top('rise'),top('steep'),v['flat'],v['descending'],v['active'],v['overlap'],v['weak'],v['faint']]
