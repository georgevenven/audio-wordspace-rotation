// CPU tokenizer only. No transformer weights, GPU offload, context or sampling.
#include "read.cpp"
extern "C" int open_vocabulary(const char *path) {
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.vocab_only=true;
    mp.n_gpu_layers=0;
    model=llama_model_load_from_file(path,mp);
    if(!model)return -1;
    vocab=llama_model_get_vocab(model);
    return llama_vocab_n_tokens(vocab);
}
