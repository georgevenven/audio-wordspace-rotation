#include "../song_states/readout.cpp"

// Independent output path. Stop after the one 512-row chunk containing the requested row.
// Read the prefix from a flat matrix using the count of enabled outputs, not token indexing.
extern "C" int fixed_prefix(const float *x,int n,int d,const int *selected,int count,
                            int endpoint,float *row) {
    if(!x||!row||!selected||count<1||n<1||n>maxctx||endpoint<0||endpoint>=n||
       d!=llama_model_n_embd_inp(model))return -1;
    std::vector<uint8_t> enabled(n,0);
    for(int i=0;i<count;i++) {
        if(selected[i]<0||selected[i]>=n)return -2;
        enabled[selected[i]]=1;
    }
    enabled[n-1]=1;
    if(!enabled[endpoint])return -3;
    clear_model();
    for(int base=0;base<=endpoint;base+=512) {
        const int width=std::min(512,n-base);
        auto batch=llama_batch_init(width,d,1);
        batch.n_tokens=width;
        size_t offset=0;
        for(int j=0;j<width;j++) {
            const int i=base+j;
            auto *dst=batch.embd+size_t(j)*d;
            if(i<=endpoint)std::copy_n(x+size_t(i)*d,d,dst);
            else for(int k=0;k<d;k++)dst[k]=-x[k];
            batch.pos[j]=i;
            batch.n_seq_id[j]=1;
            batch.seq_id[j][0]=0;
            batch.logits[j]=enabled[i];
            if(i<endpoint&&enabled[i])++offset;
        }
        const int rc=llama_decode(ctx,batch);
        llama_batch_free(batch);
        if(rc)return -4;
        if(base+width>endpoint) {
            const size_t cols=llama_vocab_n_tokens(vocab);
            const float *array=llama_get_logits(ctx);
            if(!array)return -5;
            std::copy_n(array+offset*cols,cols,row);
            return 0;
        }
    }
    return -6;
}
