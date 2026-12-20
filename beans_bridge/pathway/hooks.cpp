// Capture all late positions once. A transfer writes only the requested time range and heads.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int layers = 52, heads = 32, width = 128;
constexpr int dim = heads * width;
struct Request {
    int tokens = 0, start = 0, first = 0, end = 0;
    int seen[layers]{};
    int error = 0;
    float *capture = nullptr;
    const float *donor = nullptr;
    const uint8_t *choices = nullptr;
    std::vector<float> buffer;
};
Request req;

bool trace(ggml_tensor *tensor, bool ask, void *) {
    const char *name = tensor->name;
    if (!req.tokens || std::strncmp(name,"attn_out-",9) || std::strchr(name,' ')) return !ask;
    const int l = std::atoi(name + 9);
    if (l < 0 || l >= layers) return !ask;
    if (ask) return true;
    ++req.seen[l];
    if (!ggml_is_contiguous(tensor) || tensor->type != GGML_TYPE_F32 ||
        ggml_nelements(tensor) != req.tokens * dim) {
        req.error = -30;
        return true;
    }
    const size_t bytes = dim * sizeof(float);
    const size_t stride = (req.tokens - req.start) * dim;
    if (req.capture) {
        ggml_backend_tensor_get(tensor,req.capture + l * stride,req.start * bytes,stride * sizeof(float));
    } else {
        const auto *select = req.choices + l * heads;
        if (std::none_of(select,select + heads,[](auto b){return b != 0;})) return true;
        const size_t n = (req.end - req.first) * bytes;
        const size_t offset = req.first * bytes;
        auto *destination = req.buffer.data();
        ggml_backend_tensor_get(tensor,destination,offset,n);
        for (int t = req.first; t < req.end; ++t) {
            const auto *from = req.donor + l * stride + (t - req.start) * dim;
            auto *to = destination + (t - req.first) * dim;
            for (int h=0; h < heads; ++h) {
                if (select[h]) std::memcpy(to + h*width,from + h*width,width*sizeof(float));
            }
        }
        ggml_backend_tensor_set(tensor,destination,offset,n);
    }
    return true;
}

llama_context *watch(llama_model *model,llama_context_params settings) {
    settings.cb_eval = trace;
    settings.cb_eval_user_data = nullptr;
    return llama_init_from_model(model,settings);
}
}
#define llama_init_from_model watch
#include "../tools/vectors.cpp"
#undef llama_init_from_model

extern "C" int exchange_range(const float *input,int n,int d,float *logits,
                             int start,int first,int end,float *capture,
                             const float *donor,const uint8_t *choices) {
    if (start < 0 || start > first || first >= end || end > n || n > 512) return -11;
    if (bool(capture) == bool(donor) || bool(choices) != bool(donor)) return -12;
    req = Request{};
    req.tokens=n; req.start=start; req.first=first; req.end=end;
    req.capture=capture; req.donor=donor; req.choices=choices;
    if (donor) req.buffer.resize((end-first)*dim);
    int code=vector_infer(input,n,d,logits);
    if (!code) code=req.error;
    for (int count:req.seen) if (count!=1 && !code) code=-31;
    req = Request{};
    return code;
}
