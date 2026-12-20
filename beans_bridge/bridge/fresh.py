"""Discard even shared system tokens on every example for order-independent inference."""
from choices import *
class Fresh(Glimmer):
    def score(self,*par,**kw):
        record=super().score(*par,**kw,clear=True)
        assert self.previously==0
        return record
if __name__=='__main__':
    with Fresh() as g:
        for folder in sys.argv[1:]:
            run(Path(folder).resolve(),g,chunk=50)
