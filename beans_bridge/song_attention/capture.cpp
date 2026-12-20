// Read selected Glimmer attention channels during an ordinary vector prefill.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <vector>

namespace {
constexpr int L=52, H=32, K=2, D=128;
struct Record {
    int tokens=0, heads=0, error=0;
    int cursor[L][4]{};
    const int *sites=nullptr;
    float *data[4]{};
    std::vector<float> buffer;
};
Record rec;
bool inspect(ggml_tensor *t, bool ask, void *) {
    if (!rec.tokens || std::strchr(t->name,' ')) return !ask;
    const char *name=t->name;
    int layer=-1,which=-1;
    if (std::strncmp(name,"Qcur_rope-",10)==0) { layer=std::atoi(name+10); which=0; }
    else if (std::strncmp(name,"Kcur_rope-",10)==0) { layer=std::atoi(name+10); which=1; }
    else if (std::strncmp(name,"Vcur-",5)==0 && t->ne[0]==K*D) {layer=std::atoi(name+5); which=2;}
    else if (std::strncmp(name,"attn_out-",9)==0) {layer=std::atoi(name+9); which=3;}
    if (layer<0 || layer>=L || which<0) return !ask;
    int used=0;
    for (int j=0;j<rec.heads;++j) used+=int(rec.sites[2*j]==layer);
    if (!used) return !ask;
    if (ask) return true;
    const int width=(which==1 || which==2)?K*D:H*D;
    const int total=ggml_nelements(t),n=total/width;
    int &cursor=rec.cursor[layer][which];
    if(t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || total%width || cursor+n>rec.tokens) {
        rec.error=-100-which;
        return true;
    }
    rec.buffer.resize(total);
    ggml_backend_tensor_get(t,rec.buffer.data(),0,sizeof(float)*total);
    for(int j=0;j<rec.heads;++j) {
        if (rec.sites[2*j]!=layer) continue;
        int h=rec.sites[2*j+1];
        if(which==1 || which==2) h/=H/K;
        auto *to=rec.data[which]+size_t(j*rec.tokens+cursor)*D;
        auto *from=rec.buffer.data()+h*D;
        for(int i=0;i<n;++i) std::memcpy(to+i*D,from+i*width,D*sizeof(float));
    }
    cursor+=n;
    return true;
}
llama_context *observed(llama_model *model,llama_context_params cp) {
    cp.cb_eval=inspect;
    cp.cb_eval_user_data=nullptr;
    return llama_init_from_model(model,cp);
}
}
#define llama_init_from_model observed
#include "../syllables/stream.cpp"
#undef llama_init_from_model

extern "C" int capture_frames(const float *x,int n,int d,float *scores,const int *indices,int nh,
                              float *q,float *k,float *v,float *out) {
    if (!q || !k || !v || !out || !indices || nh<=0 || n>2048) return -61;
    for (int j=0;j<nh;++j) {
        if(indices[2*j]<0 || indices[2*j]>=L || indices[2*j+1]<0 || indices[2*j+1]>=H) return -62;
    }
    rec=Record{};
    rec.tokens=n;rec.heads=nh;rec.sites=indices;
    rec.data[0]=q;rec.data[1]=k;rec.data[2]=v;rec.data[3]=out;
    int code=start_frames(x,n,d,scores);
    if(!code) code=rec.error;
    for (int j=0;j<nh;++j) for (int i=0;i<4;++i) {
        if(rec.cursor[indices[2*j]][i]!=n && !code) code=-110-i;
    }
    rec=Record{};
    return code;
}
