// Writes the expected values in tests/data by running llama2.c itself.
//
// This is test tooling only: nothing here is linked into the engine.
// scripts/make_reference.sh downloads run.c and builds this file against it.
#define TESTING  // leaves out run.c's main()
#include "run.c"

static FILE* create(const char* dir, const char* name) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE* f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    return f;
}

// One line per case: the text in hexadecimal ("-" if empty), then the token IDs.
static void dump_tokens(FILE* f, Tokenizer* t, char* text) {
    int* tokens = malloc((strlen(text) + 3) * sizeof(int));
    int n = 0;
    encode(t, text, 1, 0, tokens, &n);
    if (!*text) fputc('-', f);
    for (unsigned char* c = (unsigned char*)text; *c; c++) fprintf(f, "%02x", *c);
    for (int i = 0; i < n; i++) fprintf(f, " %d", tokens[i]);
    fputc('\n', f);
    free(tokens);
}

static void dump_tokenizer(const char* dir, Tokenizer* t) {
    static char* sentences[] = {
        "", " ", "Hello, world!", "Once upon a time, there was a little girl named Lily.",
        "  two  spaces   and three ", "Tabs\tand\nnew\n\nlines", "It's 3.14159 and 1,000,000!",
        "ALL CAPS and MiXeD cAsE", "don't can't won't", "aaaaaaaaaaaaaaaaaaaaaaaaa",
        "Zażółć gęślą jaźń", "日本語のテキスト", "Привет, мир", "emoji 🙂🚀 and 👩‍👩‍👧", "\x80\xbf\xff\xc3",
        "literal <0x0A> and <s> and </s>", "for (int i = 0; i < n; ++i) { sum += a[i]; }",
    };
    FILE* f = create(dir, "tokenizer_cases.txt");
    for (size_t i = 0; i < sizeof(sentences) / sizeof(*sentences); i++) dump_tokens(f, t, sentences[i]);

    // Random strings: vocabulary pieces glued together, and raw bytes.
    unsigned long long rng = 1234;
    for (int i = 0; i < 300; i++) {
        char text[4096] = "";
        int parts = 1 + random_u32(&rng) % 12;
        for (int p = 0; p < parts; p++) {
            if (i % 3 != 0) {
                strcat(text, t->vocab[259 + random_u32(&rng) % (t->vocab_size - 259)]);
            } else {
                char byte[2] = {(char)(1 + random_u32(&rng) % 255), 0};
                strcat(text, byte);
            }
        }
        dump_tokens(f, t, text);
    }
    fclose(f);
}

static void dump_greedy(const char* dir, Transformer* m, Tokenizer* t) {
    static char* prompts[] = {"", "Once upon a time", "The big red dog", "Tom and Sue went to the park. They"};
    FILE* f = create(dir, "greedy_cases.txt");
    for (size_t i = 0; i < sizeof(prompts) / sizeof(*prompts); i++) {
        int tokens[1024];
        int prompt = 0;
        encode(t, prompts[i], 1, 0, tokens, &prompt);
        fprintf(f, "%d", prompt);
        int n = prompt;
        for (int pos = 0; pos < m->config.seq_len; pos++) {
            float* logits = forward(m, tokens[pos], pos);
            if (pos < prompt - 1) continue;
            int next = sample_argmax(logits, m->config.vocab_size);
            if (next == 1) break;
            tokens[n++] = next;
        }
        for (int j = 0; j < n; j++) fprintf(f, " %d", tokens[j]);
        fputc('\n', f);
    }
    fclose(f);
}

// Layout: token count, tokens, then per layer all keys and all values, then the
// logits after the last token.
static void dump_forward(const char* dir, Transformer* m, Tokenizer* t) {
    int tokens[64];
    int n = 0;
    encode(t, "Lily saw a big dog.", 1, 0, tokens, &n);
    float* logits = NULL;
    for (int pos = 0; pos < n; pos++) logits = forward(m, tokens[pos], pos);
    Config* c = &m->config;
    size_t kv_dim = c->dim / c->n_heads * c->n_kv_heads;
    FILE* f = create(dir, "forward.bin");
    fwrite(&n, sizeof(int), 1, f);
    fwrite(tokens, sizeof(int), n, f);
    for (int l = 0; l < c->n_layers; l++) {
        size_t offset = l * c->seq_len * kv_dim;
        fwrite(m->state.key_cache + offset, sizeof(float), n * kv_dim, f);
        fwrite(m->state.value_cache + offset, sizeof(float), n * kv_dim, f);
    }
    fwrite(logits, sizeof(float), c->vocab_size, f);
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s MODEL TOKENIZER OUTPUT_DIR\n", argv[0]); return 2; }
    Transformer model;
    Tokenizer tokenizer;
    build_transformer(&model, argv[1]);
    build_tokenizer(&tokenizer, argv[2], model.config.vocab_size);
    dump_tokenizer(argv[3], &tokenizer);
    dump_greedy(argv[3], &model, &tokenizer);
    dump_forward(argv[3], &model, &tokenizer);
    free_tokenizer(&tokenizer);
    free_transformer(&model);
    return 0;
}
