"""Only load the released tokenizer to verify the digital interface before GPU inference."""
from glimmer import *
class Vocabulary(Glimmer):
    def __init__(self):
        self.closed=False
        self.lib=lib=ct.CDLL(str(ROOT/'tools/vocabulary.so'))
        ip=ct.POINTER(ct.c_int)
        lib.open_vocabulary.argtypes=[ct.c_char_p]
        lib.tokenize.argtypes=[ct.c_char_p,ip,ct.c_int,ct.c_bool]
        lib.piece.argtypes=[ct.c_int,ct.c_char_p,ct.c_int]
        self.n=lib.open_vocabulary(str(ROOT/'models'/MODEL).encode())
        assert self.n==202048
if __name__=='__main__':
    with Vocabulary() as v:
        print('Vocabulary',v.n)
        for folder in sys.argv[1:]:
            jobs=jread(ROOT/folder/'jobs.json')
            lengths=[];tokens=set()
            for r in jobs.values():
                lengths.append(len(v.toks(render(r['prompt'],r.get('system'),r.get('prefix','')))))
                tokens.update(r.get('letters',[]))
            for word in tokens:v.token(word)
            print(folder,len(jobs),'largest',max(lengths),'mean',round(np.mean(lengths),1),'symbols',len(tokens))
            assert max(lengths)<=(4096 if tokens else 1792-128)

