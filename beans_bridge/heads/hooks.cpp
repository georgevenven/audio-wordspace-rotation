// Inspect or replace only the final position, before the learned attention gate.
// The inference path is the study's unchanged tools/vectors.cpp.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
namespace {
constexpr int L=52, H=32, K=2, D=128;
struct Capture {
    int tokens = 0;
    float *q=nullptr,*k=nullptr,*v=nullptr,*out=nullptr;
    const float *source=nullptr;
    const uint8_t *mask=nullptr;
    int counts[L][4] = {};
    int error = 0;
};
Capture tr;
bool callback(ggml_tensor *t, bool ask, void *) {
    if (!tr.tokens || std::strchr(t->name, ' ')) return !ask;
    const char *name=t->name;
    int layer=-1, which=-1;
    if (std::strncmp(name,"attn_out-",9)==0) {
        layer=std::atoi(name+9);
        which=3;
    } else if (tr.q && std::strncmp(name,"Qcur_rope-",10)==0) {
        layer=std::atoi(name+10);
        which=0;
    } else if (tr.k && std::strncmp(name,"Kcur_rope-",10)==0) {
        layer=std::atoi(name+10);
        which=1;
    } else if (tr.v && std::strncmp(name,"Vcur-",5)==0 && t->ne[0]==K*D) {
        layer=std::atoi(name+5);
        which=2;
    }
    if (layer<0 || layer>=L || which<0) return !ask;
    if (ask) return true;
    const int width=(which==1 || which==2)?K*D:H*D;
    if (t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nelements(t)!=width*tr.tokens) {
        if (!tr.error) std::fprintf(stderr,"Unexpected trace tensor %s, type %d, shape %lld %lld %lld %lld, contiguous %d\n",
          name,(int)t->type,(long long)t->ne[0],(long long)t->ne[1],(long long)t->ne[2],(long long)t->ne[3],int(ggml_is_contiguous(t)));
        tr.error=100+which;
        return true;
    }
    ++tr.counts[layer][which];
    const size_t row=width*sizeof(float), off=(tr.tokens-1)*row;
    if (which==0) ggml_backend_tensor_get(t,tr.q+layer*width,off,row);
    if (which==1) ggml_backend_tensor_get(t,tr.k+layer*width*tr.tokens,0,tr.tokens*row);
    if (which==2) ggml_backend_tensor_get(t,tr.v+layer*width*tr.tokens,0,tr.tokens*row);
    if (which==3) {
        float *result=tr.out+layer*width;
        ggml_backend_tensor_get(t,result,off,row);
        bool changed=false;
        if (tr.mask) {
            for(int h=0;h<H;h++) if (tr.mask[layer*H+h]) {
                std::memcpy(result+h*D,tr.source+layer*width+h*D,D*sizeof(float));
                changed=true;
            }
        }
        if(changed)ggml_backend_tensor_set(t,result,off,row);
    }
    return true;
}
llama_context *trace_context(llama_model *m, llama_context_params cp) {
    cp.cb_eval=callback;
    cp.cb_eval_user_data=nullptr;
    return llama_init_from_model(m,cp);
}
}
#define llama_init_from_model trace_context
#include "../tools/vectors.cpp"
#undef llama_init_from_model

extern "C" int record_pass(const float *input,int n,int d,float *logits,
                           float *q,float *k,float *v,float *outputs,
                           const float *alternate,const uint8_t *mask) {
    if (!outputs || n>512 || n<1 || bool(mask)!=bool(alternate)) return -10;
    tr=Capture{};
    tr.tokens=n;tr.q=q;tr.k=k;tr.v=v;tr.out=outputs;tr.source=alternate;tr.mask=mask;
    int code=vector_infer(input,n,d,logits);
    const bool capture[4]={q!=nullptr,k!=nullptr,v!=nullptr,true};
    for(int i=0;i<L;i++)for(int j=0;j<4;j++)if(capture[j] && tr.counts[i][j]!=1 && !tr.error) {
        std::fprintf(stderr,"Trace count mismatch for layer %d field %d (%d hits)\n",i,j,tr.counts[i][j]);
        tr.error=200+j;
    }
    if(!code && tr.error)code=-tr.error;
    tr=Capture{};
    return code;
}
