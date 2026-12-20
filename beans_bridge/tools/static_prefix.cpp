// Run the original scorer, retaining exactly the fixed instruction across requests.
#include "read.cpp"

extern "C" int truncate_prefix(int length) {
    if (length <= 0 || length > static_cast<int>(previous.size())) return -1;
    if (length == static_cast<int>(previous.size())) return 0;
    if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, length, -1)) return -2;
    previous.resize(length);
    return 0;
}
