#pragma once
#include <stddef.h>
#include <stdint.h>
#include "engine.h"
#include "tokenizer.h"

/* Multi-turn chat on top of engine + tokenizer; shared by the kernel REPL and the host tests. The KV cache carries the
 * conversation, so each turn only prefills its new tokens. */
struct chat {
    int pos, temp, topk;                  /* tokens in the KV cache; temperature in milli-units (0 = greedy) */
    uint64_t seed, rng;
    uint64_t np, ng;                      /* last turn: prompt tokens, generated tokens */
    uint64_t c_prefill, c_decode, c_rewrite;   /* last turn: TSC cycles (prompt+TTFT, generation, history rewrite) */
    int stop;                             /* 0 = end token, 1 = max reply length, 2 = context limit */
};

typedef void (*chat_emit)(const uint8_t *bytes, int len, void *arg);   /* called per generated token */

void chat_init(struct chat *c);
/* Runs one user turn (msg: a single line). Returns 0, or -1 if the context cannot hold the turn (nothing changed). */
int chat_turn(struct engine *e, struct tokenizer *tk, struct chat *c, const char *msg, chat_emit emit, void *arg);
