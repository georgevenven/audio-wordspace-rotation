// Local deterministic next-token scoring. No network listener, no external agent.
#include "llama.h"
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

static llama_model * model;
static llama_context * ctx;
static const llama_vocab * vocab;
static std::vector<llama_token> previous;
static int maxctx;
extern "C" int begin_model(const char *path,int n) {
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=999;
    model=llama_model_load_from_file(path,mp);
    if (!model) return -1;
    auto cp=llama_context_default_params();
    cp.n_ctx=n;
    cp.n_batch=1024;
    cp.n_ubatch=512;
    cp.n_seq_max=1;
    cp.n_threads=3;
    cp.n_threads_batch=3;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    // Full SWA allocation permits prompt reuse even for long contexts.
    cp.swa_full=true;
    ctx=llama_init_from_model(model,cp);
    if (!ctx) return -2;
    vocab=llama_model_get_vocab(model);
    maxctx=n;
    previous.clear();
    return llama_vocab_n_tokens(vocab);
}
extern "C" void end_model() {
    if(ctx)llama_free(ctx);
    if(model)llama_model_free(model);
    ctx=nullptr;model=nullptr;vocab=nullptr;
    llama_backend_free();
    previous.clear();
}
extern "C" void clear_model(){
    llama_memory_clear(llama_get_memory(ctx),false);
    previous.clear();
}
extern "C" int tokenize(const char *s, int *toks,int n, bool special){
    return llama_tokenize(vocab,s,strlen(s),toks,n,false,special);
}
extern "C" int piece(int tok,char *buf,int n) {
    return llama_token_to_piece(vocab,tok,buf,n,0,true);
}
extern "C" int is_end(int tok){return llama_vocab_is_eog(vocab,tok);}
// Remove every token after the longest identical prefix. No cross-example attention.
extern "C" int infer(const int *tokens,int n,float *logits) {
    if (n<=0 || n>maxctx) return -8;
    int common=0;
    while (common<n-1 && common<(int)previous.size() && tokens[common]==previous[common]) common++;
    if (common<(int)previous.size()) {
        auto memory=llama_get_memory(ctx);
        if (!common || !llama_memory_seq_rm(memory,0,common,-1)) {clear_model();common=0;}
    }
    for (int pos=common;pos<n;) {
        int cur=std::min(1024,n-pos);
        auto batch=llama_batch_init(cur,0,1);
        batch.n_tokens=cur;
        for(int i=0;i<cur;i++) {
            batch.token[i]=tokens[pos+i];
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
    previous.assign(tokens,tokens+n);
    return common;
}
