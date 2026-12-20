// Start a fresh prompt from continuous input rows, then let Glimmer produce ordinary tokens.
#include "../tools/read.cpp"

extern "C" int start_frames(const float *x,int n,int d,float *logits) {
    if (!x || !logits || n<1 || n>maxctx || d!=llama_model_n_embd_inp(model)) return -11;
    clear_model();
    for (int start=0; start<n;) {
        int step=std::min(1024,n-start);
        llama_batch b=llama_batch_init(step,d,1);
        b.n_tokens=step;
        std::memcpy(b.embd,x+start*d,step*d*sizeof(float));
        for (int i=0;i<step;++i) {
            b.pos[i]=start+i;
            b.n_seq_id[i]=1;
            b.seq_id[i][0]=0;
            b.logits[i]=start+i==n-1;
        }
        int rc=llama_decode(ctx,b);
        llama_batch_free(b);
        if (rc!=0) return -20-rc;
        start+=step;
    }
    const float *scores=llama_get_logits_ith(ctx,-1);
    if (!scores) return -12;
    std::memcpy(logits,scores,sizeof(float)*llama_vocab_n_tokens(vocab));
    return 0;
}

extern "C" int generate_frames(int start,int limit,int *output) {
    if (start<1 || limit<1 || start+limit>maxctx || !output) return -13;
    auto b=llama_batch_init(1,0,1);
    b.n_tokens=1;
    b.n_seq_id[0]=1;
    b.seq_id[0][0]=0;
    b.logits[0]=true;
    int count=0;
    for (int i=0;i<limit;++i) {
        auto *scores=llama_get_logits_ith(ctx,-1);
        if (!scores) { count=-14; break; }
        int winner=std::max_element(scores,scores+llama_vocab_n_tokens(vocab))-scores;
        if (!std::isfinite(scores[winner])) { count=-15; break; }
        output[count++]=winner;
        if (llama_vocab_is_eog(vocab,winner) || i+1==limit) break;
        b.token[0]=winner;
        b.pos[0]=start+i;
        int rc=llama_decode(ctx,b);
        if (rc!=0) { count=-30-rc; break; }
    }
    llama_batch_free(b);
    return count;
}
