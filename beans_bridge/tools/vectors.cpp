// The same inference code plus an entry point for continuous input embeddings.
#include "read.cpp"
extern "C" int vector_infer(const float *input,int n,int d,float *logits) {
    if (n<=0 || n>maxctx || d!=llama_model_n_embd_inp(model)) return -8;
    clear_model();
    for (int pos=0;pos<n;) {
        int cur=std::min(1024,n-pos);
        auto batch=llama_batch_init(cur,d,1);
        batch.n_tokens=cur;
        std::memcpy(batch.embd,input+pos*d,sizeof(float)*cur*d);
        for (int i=0;i<cur;i++) {
            batch.pos[i]=pos+i;
            batch.n_seq_id[i]=1;
            batch.seq_id[i][0]=0;
            batch.logits[i]=(pos+i==n-1);
        }
        int rc=llama_decode(ctx,batch);
        llama_batch_free(batch);
        if(rc!=0) {clear_model();return -20-rc;}
        pos+=cur;
    }
    auto ptr=llama_get_logits_ith(ctx,-1);
    if (!ptr) {clear_model();return -9;}
    std::memcpy(logits,ptr,sizeof(float)*llama_vocab_n_tokens(vocab));
    clear_model();
    return 0;
}
