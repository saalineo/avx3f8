#include "chat.h"
#include "platform.h"

#define MAX_REPLY 1024
#define MAX_PROMPT 2048

static int toks[MAX_PROMPT], reply[MAX_REPLY];

void chat_init(struct chat *c) { memset(c, 0, sizeof *c); c->topk = 40; c->seed = c->rng = 1; }

int chat_turn(struct engine *e, struct tokenizer *tk, struct chat *c, const char *msg, chat_emit emit, void *arg) {
    const struct tok_header *h = tk->h;
    uint64_t t0 = plat_rdtsc();
    int tail, np = tok_chat_turn(tk, c->pos == 0, msg, toks, MAX_PROMPT, &tail);
    if (np < 0 || c->pos + np + 2 >= e->ctx) return -1;
    engine_prefill(e, toks, np, c->pos);
    uint64_t t1 = plat_rdtsc();
    int pos = c->pos + np, gen = 0, prev = toks[np - 1];
    c->stop = 0;
    while (gen < MAX_REPLY) {
        int next = engine_sample(e, c->temp, c->topk, &c->rng);
        if (next == (int)h->im_end || next == (int)h->eos || (h->type == 0 && next == (int)h->bos)) break;
        int len; const uint8_t *p = tok_piece(tk, prev, next, &len);
        emit(p, len, arg);
        reply[gen++] = next; prev = next;
        if (pos + 1 >= e->ctx) { c->stop = 2; break; }
        engine_forward(e, next, pos++);
    }
    if (gen >= MAX_REPLY && !c->stop) c->stop = 1;
    uint64_t t2 = plat_rdtsc();
    if (tail) {   /* history must look like the HF template: past assistant turns carry no empty <think></think> block */
        pos = c->pos + np - tail;
        if (gen) engine_prefill(e, reply, gen, pos);
        pos += gen;
    }
    c->pos = pos;
    c->np = (uint64_t)np; c->ng = (uint64_t)gen;
    c->c_prefill = t1 - t0; c->c_decode = t2 - t1; c->c_rewrite = plat_rdtsc() - t2;
    return 0;
}
