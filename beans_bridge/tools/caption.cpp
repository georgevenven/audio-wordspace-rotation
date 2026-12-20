// Independent sequences with separate KV IDs for local greedy caption decoding.
#include "read.cpp"
static int capacity;
extern "C" int open_captions(const char *path, int width, int streams) {
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=999;
    model=llama_model_load_from_file(path,mp);
    if(!model)return -1;
    auto cp=llama_context_default_params();
    cp.n_ctx=width*streams;
    cp.n_seq_max=streams;
    cp.n_batch=1024;
    cp.n_ubatch=512;
    cp.n_threads=3;
    cp.n_threads_batch=3;
    cp.swa_full=true;
    cp.kv_unified=true;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    ctx=llama_init_from_model(model,cp);
    if(!ctx)return -2;
    vocab=llama_model_get_vocab(model);
    capacity=streams;
    maxctx=width;
    return llama_vocab_n_tokens(vocab);
}
static void put(llama_batch &b,int seq,int pos,int token,bool output) {
    int i=b.n_tokens++;
    b.token[i]=token;
    b.pos[i]=pos;
    b.n_seq_id[i]=1;
    b.seq_id[i][0]=seq;
    b.logits[i]=output;
}
extern "C" int greedy_many(const int *packed,const int *lengths,int n,int limit,int *result) {
    if(n<1||n>capacity)return -3;
    for(int i=0;i<n;i++)if(lengths[i]<1||lengths[i]+limit>maxctx)return -4;
    clear_model();
    auto b=llama_batch_init(1024,0,1);
    b.n_tokens=0;
    int nt=llama_vocab_n_tokens(vocab);
    std::vector<int> last(n,-1);
    auto flush=[&](){
        if(!b.n_tokens)return 0;
        int status=llama_decode(ctx,b);
        if(status)return status;
        for(int i=0;i<b.n_tokens;i++)if(b.logits[i]){
            auto logits=llama_get_logits_ith(ctx,i);
            if(!logits)return -5;
            auto best=std::max_element(logits,logits+nt);
            if(!std::isfinite(*best))return -6;
            last[b.seq_id[i][0]]=int(best-logits);
        }
        b.n_tokens=0;
        return 0;
    };
    int rc=0;
    for(int i=0;i<n && !rc;i++){
        for(int j=0;j<lengths[i];j++){
            put(b,i,j,*packed++,j==lengths[i]-1);
            if(b.n_tokens==1024 && (rc=flush()))break;
        }
    }
    if(!rc)rc=flush();
    for(int step=0;step<limit && !rc;step++){
        for(int i=0;i<n;i++){
            int tok=last[i];
            if(tok<0||llama_vocab_is_eog(vocab,tok)||llama_vocab_is_control(vocab,tok))continue;
            result[i*limit+step]=tok;
            put(b,i,lengths[i]+step,tok,true);
        }
        if(b.n_tokens==0||step+1==limit)break;
        rc=flush();
    }
    llama_batch_free(b);
    clear_model();
    return rc;
}
