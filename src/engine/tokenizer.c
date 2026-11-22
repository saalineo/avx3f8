#include "tokenizer.h"
#include "platform.h"

#define MAXTOK 8192   /* longest chunk / pending token list handled per call */

static inline const uint8_t *piece(const struct tokenizer *t, uint32_t id, uint32_t *len) {
    *len = t->offs[id + 1] - t->offs[id];
    return t->pool + t->offs[id];
}

static int cmp_piece(const struct tokenizer *t, uint32_t id, const uint8_t *s, uint32_t n) {
    uint32_t l; const uint8_t *p = piece(t, id, &l);
    uint32_t m = l < n ? l : n;
    int c = memcmp(p, s, m);
    return c ? c : (l < n ? -1 : l > n);
}

static int lookup(const struct tokenizer *t, const uint8_t *s, uint32_t n) {   /* type 0 */
    int lo = 0, hi = (int)t->h->vocab - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2, c = cmp_piece(t, t->sorted[mid], s, n);
        if (c == 0) return (int)t->sorted[mid];
        if (c < 0) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

static inline uint32_t hash2(uint32_t a, uint32_t b) {
    uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u;
    return h ^ (h >> 15);
}

int tok_init(struct tokenizer *t, const void *blob, size_t size) {
    const struct tok_header *h = blob;
    const uint8_t *b = blob;
    if (size < sizeof *h || h->magic != TOK_MAGIC || h->version != 1 || h->type > 1) return -1;
    memset(t, 0, sizeof *t);
    t->h = h;
    t->offs = (const uint32_t *)(b + h->off_offs);
    t->pool = b + h->off_pool;
    if (h->type == 0) {
        t->scores = (const float *)(b + h->off_scores);
        t->sorted = plat_calloc(4 * (size_t)h->vocab);
        if (!t->sorted) return -1;
        for (uint32_t i = 0; i < h->vocab; i++) t->sorted[i] = i;
        for (uint32_t gap = h->vocab / 2; gap; gap /= 2)   /* shell sort by piece bytes, ties by id */
            for (uint32_t i = gap; i < h->vocab; i++) {
                uint32_t v = t->sorted[i], j = i, l; const uint8_t *p = piece(t, v, &l);
                while (j >= gap) {
                    int c = cmp_piece(t, t->sorted[j - gap], p, l);
                    if (c < 0 || (c == 0 && t->sorted[j - gap] < v)) break;
                    t->sorted[j] = t->sorted[j - gap]; j -= gap;
                }
                t->sorted[j] = v;
            }
    } else {
        t->b2i = (const uint32_t *)(b + h->off_b2i);
        t->merges = (const uint32_t *)(b + h->off_merges);
        uint32_t cap = 1; while (cap < 2 * h->n_merges + 2) cap <<= 1;
        t->ht = plat_calloc(4 * (size_t)cap);
        if (!t->ht) return -1;
        t->ht_mask = cap - 1;
        for (uint32_t i = 0; i < h->n_merges; i++) {
            uint32_t k = hash2(t->merges[3 * i], t->merges[3 * i + 1]) & t->ht_mask;
            while (t->ht[k]) k = (k + 1) & t->ht_mask;
            t->ht[k] = i + 1;
        }
    }
    return 0;
}

static int encode0(const struct tokenizer *t, const char *text, int bos, int *out, int max_out) {
    int n = 0;
    uint8_t buf[8];
    if (bos) out[n++] = (int)t->h->bos;
    if (text[0]) {
        int sp = lookup(t, (const uint8_t *)" ", 1);
        if (sp >= 0) out[n++] = sp;
    }
    uint32_t len = 0;
    for (const uint8_t *c = (const uint8_t *)text; *c; c++) {
        if ((*c & 0xC0) != 0x80) len = 0;
        buf[len++] = *c;
        if ((c[1] & 0xC0) == 0x80 && len < 4) continue;
        int id = lookup(t, buf, len);
        if (n + (int)len + 1 > max_out) return -1;
        if (id >= 0) out[n++] = id;
        else for (uint32_t i = 0; i < len; i++) out[n++] = buf[i] + 3;   /* byte fallback */
        len = 0;
    }
    for (;;) {   /* merge the best-scoring adjacent pair until none merges */
        float best = -1e10f; int bi = -1, bid = -1;
        for (int i = 0; i + 1 < n; i++) {
            uint32_t la, lb; const uint8_t *pa = piece(t, out[i], &la), *pb = piece(t, out[i + 1], &lb);
            uint8_t m[256];
            if (la + lb > sizeof m) continue;   /* no vocab entry is this long */
            memcpy(m, pa, la); memcpy(m + la, pb, lb);
            int id = lookup(t, m, la + lb);
            if (id >= 0 && t->scores[id] > best) { best = t->scores[id]; bi = i; bid = id; }
        }
        if (bi < 0) break;
        out[bi] = bid;
        for (int i = bi + 1; i + 1 < n; i++) out[i] = out[i + 1];
        n--;
    }
    return n;
}

/* ---- type 1: Qwen2/3-style pre-tokenizer. Non-ASCII bytes count as letters (no Unicode tables). ---- */
static int is_letter(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80; }
static int is_digit(int c) { return c >= '0' && c <= '9'; }
static int is_nl(int c) { return c == '\n' || c == '\r'; }
static int is_ws(int c) { return c == ' ' || (c >= 9 && c <= 13); }
static int lower(int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }

/* Length of the pre-token starting at s[0] (s[0] != 0). */
static int chunk_len(const uint8_t *s) {
    int c = s[0];
    if (c == '\'') {   /* (?i:'s|'t|'re|'ve|'m|'ll|'d) */
        int a = lower(s[1]), b = lower(s[2]);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    }
    int j = 0;   /* [^\r\n\p{L}\p{N}]?\p{L}+ */
    if (!is_nl(c) && !is_letter(c) && !is_digit(c) && is_letter(s[1])) j = 1;
    if (is_letter(s[j])) { while (is_letter(s[j])) j++; return j; }
    if (is_digit(c)) return 1;
    j = c == ' ';   /* ' ?[^\s\p{L}\p{N}]+[\r\n]*' */
    if (s[j] && !is_ws(s[j]) && !is_letter(s[j]) && !is_digit(s[j])) {
        while (s[j] && !is_ws(s[j]) && !is_letter(s[j]) && !is_digit(s[j])) j++;
        while (is_nl(s[j])) j++;
        return j;
    }
    int w = 0, last_nl = -1;   /* whitespace run */
    while (s[w] && is_ws(s[w])) { if (is_nl(s[w])) last_nl = w; w++; }
    if (last_nl >= 0) return last_nl + 1;           /* \s*[\r\n]+ */
    if (s[w] && w > 1) return w - 1;                /* \s+(?!\S) */
    return w;                                       /* \s+ */
}

static int encode_chunk(const struct tokenizer *t, const uint8_t *s, int n, int *out) {
    int ids[MAXTOK];
    if (n > MAXTOK) n = MAXTOK;
    for (int i = 0; i < n; i++) ids[i] = (int)t->b2i[s[i]];
    for (;;) {
        uint32_t best = 0xFFFFFFFFu; int bi = -1;
        for (int i = 0; i + 1 < n; i++) {
            uint32_t k = hash2((uint32_t)ids[i], (uint32_t)ids[i + 1]) & t->ht_mask, e;
            while ((e = t->ht[k])) {
                const uint32_t *m = t->merges + 3 * (e - 1);
                if (m[0] == (uint32_t)ids[i] && m[1] == (uint32_t)ids[i + 1]) { if (e - 1 < best) { best = e - 1; bi = i; } break; }
                k = (k + 1) & t->ht_mask;
            }
        }
        if (bi < 0) break;
        ids[bi] = (int)t->merges[3 * best + 2];
        for (int i = bi + 1; i + 1 < n; i++) ids[i] = ids[i + 1];
        n--;
    }
    for (int i = 0; i < n; i++) out[i] = ids[i];
    return n;
}

/* Added tokens (<|im_start|> etc.) are matched literally before pre-tokenizing, as HF does. */
static int match_special(const struct tokenizer *t, const uint8_t *s, int *len) {
    const struct tok_header *h = t->h;
    const uint32_t ids[5] = { h->im_start, h->im_end, h->think_start, h->think_end, h->eos };
    for (int k = 0; k < 5; k++) {
        if (ids[k] == TOK_NONE) continue;
        uint32_t l; const uint8_t *p = piece(t, ids[k], &l);
        uint32_t i = 0;
        while (i < l && s[i] == p[i]) i++;
        if (l && i == l) { *len = (int)l; return (int)ids[k]; }
    }
    return -1;
}

int tok_encode(const struct tokenizer *t, const char *text, int bos, int *out, int max_out) {
    if (t->h->type == 0) return encode0(t, text, bos, out, max_out);
    int n = 0, tmp[MAXTOK];
    const uint8_t *s = (const uint8_t *)text;
    while (*s) {
        int sl, sid = *s == '<' ? match_special(t, s, &sl) : -1;
        if (sid >= 0) { if (n + 1 > max_out) return -1; out[n++] = sid; s += sl; continue; }
        int len = chunk_len(s), skip;
        for (int j = 1; j < len; j++) if (s[j] == '<' && match_special(t, s + j, &skip) >= 0) { len = j; break; }
        int k = encode_chunk(t, s, len, tmp);
        if (n + k > max_out) return -1;
        for (int i = 0; i < k; i++) out[n++] = tmp[i];
        s += len;
    }
    return n;
}

int tok_chat_turn(const struct tokenizer *t, int first, const char *msg, int *out, int max_out, int *think_tail) {
    const struct tok_header *h = t->h;
    if (think_tail) *think_tail = 0;
    if (h->im_start == TOK_NONE) return tok_encode(t, msg, first, out, max_out);
    int n = 0, k;
#define PUT(id) do { if (n >= max_out) return -1; out[n++] = (int)(id); } while (0)
#define TEXT(s) do { k = tok_encode(t, s, 0, out + n, max_out - n); if (k < 0) return -1; n += k; } while (0)
    if (!first) { PUT(h->im_end); TEXT("\n"); }
    PUT(h->im_start); TEXT("user\n"); TEXT(msg); PUT(h->im_end); TEXT("\n");
    PUT(h->im_start); TEXT("assistant\n");
    if (h->think_start != TOK_NONE && h->think_end != TOK_NONE) {
        int at = n;
        PUT(h->think_start); TEXT("\n\n"); PUT(h->think_end); TEXT("\n\n");
        if (think_tail) *think_tail = n - at;
    }
#undef PUT
#undef TEXT
    return n;
}

const uint8_t *tok_piece(struct tokenizer *t, int prev, int id, int *len) {
    uint32_t l; const uint8_t *p = piece(t, (uint32_t)id, &l);
    if (t->h->type == 0) {
        if (prev == (int)t->h->bos && l && p[0] == ' ') { p++; l--; }   /* strip the dummy-prefix space after BOS */
        if (l == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {   /* <0xHH> raw byte */
            int v = 0;
            for (int i = 3; i < 5; i++) v = v * 16 + (p[i] <= '9' ? p[i] - '0' : (p[i] | 32) - 'a' + 10);
            t->scratch = (uint8_t)v; p = &t->scratch; l = 1;
        }
    }
    *len = (int)l;
    return p;
}
