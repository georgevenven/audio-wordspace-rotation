// Keep the original attention computation. Request a next-token distribution at every frame.
#include "../syllables/stream.cpp"
extern "C" int observe_sequence(const float *x,int n,int d,const int *chosen,int k,
                                 const int *positions,int m,float *sampled,int *top,float *final) {
    if (!x || n<1 || n>maxctx || d!=llama_model_n_embd_inp(model) || !positions || m<1 || k<1) return -40;
    const int words=llama_vocab_n_tokens(vocab);
    if (!chosen || !top || !sampled || !final) return -41;
    for (int j=0;j<k;++j) if (chosen[j]<0 || chosen[j]>=words) return -42;
    for (int t=0;t<m;++t)
        if (positions[t]<0 || positions[t]>=n || (t>0 && positions[t-1]>=positions[t])) return -43;
    clear_model();
    int j=0;
    for (int start=0;start<n;) {
        const int step=std::min(512,n-start);
        auto b=llama_batch_init(step,d,1);
        b.n_tokens=step;
        std::memcpy(b.embd,x+start*d,sizeof(float)*step*d);
        int cursor=j;
        for (int i=0;i<step;++i) {
            const int t=start+i;
            bool at=cursor<m && positions[cursor]==t;
            b.pos[i]=t;
            b.n_seq_id[i]=1;
            b.seq_id[i][0]=0;
            b.logits[i]=at || t==n-1;
            if (at) ++cursor;
        }
        const int rc=llama_decode(ctx,b);
        llama_batch_free(b);
        if (rc!=0) return -50-rc;
        for (;j<cursor;++j) {
            const int i=positions[j]-start;
            const float *p=llama_get_logits_ith(ctx,i);
            if (!p) return -44;
            top[j]=std::max_element(p,p+words)-p;
            for (int z=0;z<k;++z) sampled[k*j+z]=p[chosen[z]];
        }
        if (start+step==n) {
            const float *p=llama_get_logits_ith(ctx,-1);
            if (!p) return -45;
            std::memcpy(final,p,sizeof(float)*words);
        }
        start+=step;
    }
    return j==m ? 0 : -46;
}
