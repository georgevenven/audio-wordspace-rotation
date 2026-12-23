// Continuous-embedding inference with exact KV-cache prefix reuse for ESC-50 few-shot benchmark.
// Does NOT modify any existing sealed files in beans_bridge/tools/.
#include "../tools/read.cpp"

static int vec_prefix_len = 0;

extern "C" int get_n_embd_inp() {
    if (!model) return -1;
    return llama_model_n_embd_inp(model);
}

extern "C" int vector_prefill(const float *prefix, int n_prefix, int d) {
    if (!ctx || !model) return -7;
    if (n_prefix <= 0 || n_prefix >= maxctx || d != llama_model_n_embd_inp(model)) return -8;
    clear_model();
    vec_prefix_len = 0;
    for (int pos = 0; pos < n_prefix;) {
        int cur = std::min(1024, n_prefix - pos);
        auto batch = llama_batch_init(cur, d, 1);
        batch.n_tokens = cur;
        std::memcpy(batch.embd, prefix + static_cast<size_t>(pos) * d, sizeof(float) * static_cast<size_t>(cur) * d);
        for (int i = 0; i < cur; i++) {
            batch.pos[i] = pos + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (pos + i == n_prefix - 1);
        }
        int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            clear_model();
            vec_prefix_len = 0;
            return -20 - rc;
        }
        pos += cur;
    }
    vec_prefix_len = n_prefix;
    return 0;
}

extern "C" int vector_eval_suffix(const float *suffix, int n_suffix, int d, float *logits) {
    if (!ctx || !model) return -7;
    if (vec_prefix_len <= 0 || n_suffix <= 0 || vec_prefix_len + n_suffix > maxctx || d != llama_model_n_embd_inp(model)) {
        return -8;
    }
    if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, vec_prefix_len, -1)) {
        return -3;
    }
    for (int pos = 0; pos < n_suffix;) {
        int cur = std::min(1024, n_suffix - pos);
        auto batch = llama_batch_init(cur, d, 1);
        batch.n_tokens = cur;
        std::memcpy(batch.embd, suffix + static_cast<size_t>(pos) * d, sizeof(float) * static_cast<size_t>(cur) * d);
        for (int i = 0; i < cur; i++) {
            batch.pos[i] = vec_prefix_len + pos + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (pos + i == n_suffix - 1);
        }
        int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            return -20 - rc;
        }
        pos += cur;
    }
    auto ptr = llama_get_logits_ith(ctx, -1);
    if (!ptr) return -9;
    std::memcpy(logits, ptr, sizeof(float) * llama_vocab_n_tokens(vocab));
    return 0;
}

extern "C" int vector_infer_uncached(const float *input, int n, int d, float *logits) {
    if (!ctx || !model) return -7;
    if (n <= 0 || n > maxctx || d != llama_model_n_embd_inp(model)) return -8;
    clear_model();
    vec_prefix_len = 0;
    for (int pos = 0; pos < n;) {
        int cur = std::min(1024, n - pos);
        auto batch = llama_batch_init(cur, d, 1);
        batch.n_tokens = cur;
        std::memcpy(batch.embd, input + static_cast<size_t>(pos) * d, sizeof(float) * static_cast<size_t>(cur) * d);
        for (int i = 0; i < cur; i++) {
            batch.pos[i] = pos + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (pos + i == n - 1);
        }
        int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            clear_model();
            return -20 - rc;
        }
        pos += cur;
    }
    auto ptr = llama_get_logits_ith(ctx, -1);
    if (!ptr) {
        clear_model();
        return -9;
    }
    std::memcpy(logits, ptr, sizeof(float) * llama_vocab_n_tokens(vocab));
    clear_model();
    return 0;
}
