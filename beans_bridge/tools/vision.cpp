// Single-image direct inference on the same text model, using Meta's released projector.
#include "read.cpp"
#include "mtmd.h"
#include "mtmd-helper.h"
static mtmd_context * image_context;
extern "C" int start_vision(const char * file,int max_tokens) {
    auto p=mtmd_context_params_default();
    p.use_gpu=true;p.n_threads=3;p.print_timings=false;
    p.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.image_max_tokens=max_tokens;
    p.media_marker="<|patch|>";
    p.warmup=false;
    image_context=mtmd_init_from_file(file,model,p);
    return (image_context && mtmd_support_vision(image_context)) ? 0 : -1;
}
extern "C" void stop_vision(){
    if(image_context)mtmd_free(image_context);
    image_context=nullptr;
}
extern "C" int vision_infer(const char *prompt,const unsigned char *rgb,int width,int height,float *logits) {
    clear_model();
    auto b=mtmd_bitmap_init(width,height,rgb);
    if(!b)return -5;
    const mtmd_bitmap * bitmaps[]={b};
    auto chunks=mtmd_input_chunks_init();
    mtmd_input_text text={prompt,strlen(prompt),false,true};
    int rc=mtmd_tokenize(image_context,chunks,&text,bitmaps,1);
    llama_pos past=0;
    if (!rc && mtmd_helper_get_n_tokens(chunks)>(size_t)maxctx)rc=12;
    if (!rc)rc=mtmd_helper_eval_chunks(image_context,ctx,chunks,0,0,1024,true,&past);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(b);
    if(rc) {clear_model();return -20-rc;}
    auto ptr=llama_get_logits_ith(ctx,-1);
    if(!ptr) {clear_model();return -9;}
    std::memcpy(logits,ptr,sizeof(float)*llama_vocab_n_tokens(vocab));
    clear_model();
    return past;
}
