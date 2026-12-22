/* Fast enumeration of reconstructed words from one parent word.
 *
 * Same language as basingrammar.enumerate.closure: breadth-first closure under
 * every rule variant at every cyclic position, each child brought to canonical
 * form (least rotation of the word or of its mirror image, Booth's algorithm).
 * Tokens are small integers numbered in Python tuple order, so comparing
 * integers equals comparing tokens.  Compiled on first use by fastenum.py.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAXLEN 512
#define MAXROOT 4096
typedef int16_t tok;

typedef struct {
    int nt, nr, max_motifs;
    const tok *mirror;                 /* token -> mirrored token */
    const uint8_t *visible, *priv;     /* motif token; internal token */
    const int32_t *seg_off, *seg_len;  /* token -> stretch of the parent rim, as turns (+1/-1, 0 = unknown) */
    const int8_t *seg;
    const int32_t *b_off, *b_len, *o_off, *o_len, *inc;  /* rule variants: base -> output, atoms added */
    const tok *b, *o;
    int32_t *first_off, *first_idx, *dvis;
} Ctx;

void *ctx_new(int nt, int nr, int max_motifs, const tok *mirror, const uint8_t *visible, const uint8_t *priv,
              const int32_t *seg_off, const int32_t *seg_len, const int8_t *seg,
              const int32_t *b_off, const int32_t *b_len, const tok *b,
              const int32_t *o_off, const int32_t *o_len, const tok *o, const int32_t *inc) {
    Ctx *c = malloc(sizeof(Ctx));
    c->nt = nt; c->nr = nr; c->max_motifs = max_motifs; c->mirror = mirror; c->visible = visible; c->priv = priv;
    c->seg_off = seg_off; c->seg_len = seg_len; c->seg = seg;
    c->b_off = b_off; c->b_len = b_len; c->b = b; c->o_off = o_off; c->o_len = o_len; c->o = o; c->inc = inc;
    c->first_off = calloc(nt + 1, 4); c->first_idx = malloc((nr + 1) * 4); c->dvis = calloc(nr + 1, 4);
    for (int r = 0; r < nr; r++) {
        c->first_off[b[b_off[r]] + 1]++;
        for (int q = 0; q < o_len[r]; q++) c->dvis[r] += visible[o[o_off[r] + q]];
        for (int q = 0; q < b_len[r]; q++) c->dvis[r] -= visible[b[b_off[r] + q]];
    }
    for (int t = 0; t < nt; t++) c->first_off[t + 1] += c->first_off[t];
    int32_t *fill = calloc(nt + 1, 4);
    for (int r = 0; r < nr; r++) { int t = b[b_off[r]]; c->first_idx[c->first_off[t] + fill[t]++] = r; }
    free(fill);
    return c;
}
void ctx_free(void *p) { Ctx *c = p; free(c->first_off); free(c->first_idx); free(c->dvis); free(c); }

/* ---- canonical form ---- */
static int least_rotation(const tok *s, int n) {
    int f[2 * MAXLEN], k = 0;
    for (int i = 0; i < 2 * n; i++) f[i] = -1;
    for (int j = 1; j < 2 * n; j++) {
        tok sj = s[j % n]; int i = f[j - k - 1];
        while (i != -1 && sj != s[(k + i + 1) % n]) { if (sj < s[(k + i + 1) % n]) k = j - i - 1; i = f[i]; }
        if (sj != s[(k + i + 1) % n]) { if (sj < s[k % n]) k = j; f[j - k] = -1; }
        else f[j - k] = i + 1;
    }
    return k % n;
}
static void canon(const Ctx *c, const tok *w, int n, tok *out) {
    tok m[MAXLEN]; const tok *best = w;
    for (int i = 0; i < n; i++) m[i] = c->mirror[w[n - 1 - i]];
    int a = least_rotation(w, n), b = least_rotation(m, n), start = a;
    for (int k = 0; k < n; k++) {
        tok x = m[(b + k) % n], y = w[(a + k) % n];
        if (x != y) { if (x < y) { best = m; start = b; } break; }
    }
    for (int k = 0; k < n; k++) out[k] = best[(start + k) % n];
}

/* ---- hash set of words ---- */
typedef struct { tok *arena; int64_t used, cap, n, ncap, nslot; int64_t *off, *slot; int32_t *len, *added; } Set;
static uint64_t hash(const tok *w, int n) {
    uint64_t h = 1469598103934665603ULL ^ (uint64_t)n;
    for (int i = 0; i < n; i++) { h ^= (uint16_t)w[i]; h *= 1099511628211ULL; }
    return h ^ (h >> 29);
}
static void set_init(Set *s) {
    s->cap = 1 << 16; s->arena = malloc(s->cap * sizeof(tok)); s->used = 0; s->n = 0; s->ncap = 1 << 12;
    s->off = malloc(s->ncap * 8); s->len = malloc(s->ncap * 4); s->added = malloc(s->ncap * 4);
    s->nslot = 1 << 13; s->slot = malloc(s->nslot * 8); memset(s->slot, -1, s->nslot * 8);
}
static void set_free(Set *s) { free(s->arena); free(s->off); free(s->len); free(s->added); free(s->slot); }
/* 0 = added or already there; 1 = already there with another atom count */
static int set_add(Set *s, const tok *w, int n, int added) {
    uint64_t mask = s->nslot - 1, h = hash(w, n) & mask;
    for (; s->slot[h] >= 0; h = (h + 1) & mask) {
        int64_t j = s->slot[h];
        if (s->len[j] == n && !memcmp(s->arena + s->off[j], w, n * sizeof(tok))) return s->added[j] != added;
    }
    while (s->used + n > s->cap) { s->cap *= 2; s->arena = realloc(s->arena, s->cap * sizeof(tok)); }
    if (s->n == s->ncap) {
        s->ncap *= 2; s->off = realloc(s->off, s->ncap * 8); s->len = realloc(s->len, s->ncap * 4); s->added = realloc(s->added, s->ncap * 4);
    }
    memcpy(s->arena + s->used, w, n * sizeof(tok));
    s->off[s->n] = s->used; s->len[s->n] = n; s->added[s->n] = added; s->slot[h] = s->n; s->used += n; s->n++;
    if (s->n * 2 > s->nslot) {
        s->nslot *= 2; free(s->slot); s->slot = malloc(s->nslot * 8); memset(s->slot, -1, s->nslot * 8); mask = s->nslot - 1;
        for (int64_t i = 0; i < s->n; i++) {
            h = hash(s->arena + s->off[i], s->len[i]) & mask;
            while (s->slot[h] >= 0) h = (h + 1) & mask;
            s->slot[h] = i;
        }
    }
    return 0;
}

/* Parent rim length and twice the enclosed area (triangular-lattice units); area 0 if the turns are not known. */
static const int DU[6] = {1, 0, -1, -1, 0, 1}, DV[6] = {0, 1, 1, 0, -1, -1};
static void rim(const Ctx *c, const tok *w, int n, int32_t *length, int64_t *area2) {
    int8_t r[MAXROOT]; int L = 0; *area2 = 0;
    for (int i = 0; i < n; i++) {
        int k = c->seg_len[w[i]];
        if (L + k <= MAXROOT) memcpy(r + L, c->seg + c->seg_off[w[i]], k);
        L += k;
    }
    *length = L;
    if (L > MAXROOT) return;
    int64_t u = 0, v = 0, a = 0; int h = 0;
    for (int i = 0; i < L; i++) {
        if (r[i] == 0) return;
        int64_t nu = u + DU[h], nv = v + DV[h];
        a += u * nv - nu * v; u = nu; v = nv;
        h = (h + r[(i + 1) % L] + 6) % 6;
    }
    if (u == 0 && v == 0) *area2 = a;
}

/* Every word derived from `parent`.  Results stay in a handle until released. */
typedef struct { int64_t n, ntok; tok *t; int32_t *len, *added, *rim_len; int64_t *area2; } Result;
/* error: 1 word too long, 2 one word with two atom counts */
Result *closure(const void *ctx, const tok *parent, int n0, int max_added, int *error) {
    const Ctx *c = ctx; Set s; tok a[MAXLEN], buf[MAXLEN], w[MAXLEN];
    *error = 0;
    if (n0 > MAXLEN) { *error = 1; return NULL; }
    set_init(&s); canon(c, parent, n0, a); set_add(&s, a, n0, 0);
    for (int64_t j = 0; j < s.n && !*error; j++) {
        int n = s.len[j], added = s.added[j], vis = 0;
        memcpy(w, s.arena + s.off[j], n * sizeof(tok));
        for (int q = 0; q < n; q++) vis += c->visible[w[q]];
        for (int st = 0; st < n && !*error; st++)
            for (int x = c->first_off[w[st]]; x < c->first_off[w[st] + 1]; x++) {
                int r = c->first_idx[x], lb = c->b_len[r], lo = c->o_len[r], m = lo + n - lb, k = 1;
                if (lb > n || added + c->inc[r] > max_added || vis + c->dvis[r] > c->max_motifs) continue;
                while (k < lb && w[(st + k) % n] == c->b[c->b_off[r] + k]) k++;
                if (k < lb) continue;
                if (m > MAXLEN) { *error = 1; break; }
                memcpy(buf, c->o + c->o_off[r], lo * sizeof(tok));
                for (int q = 0; q < n - lb; q++) buf[lo + q] = w[(st + lb + q) % n];
                canon(c, buf, m, a);
                if (set_add(&s, a, m, added + c->inc[r])) { *error = 2; break; }
            }
    }
    if (*error) { set_free(&s); return NULL; }
    Result *R = malloc(sizeof(Result)); int64_t n = 0, nt = 0;
    R->t = malloc((s.used + 1) * sizeof(tok)); R->len = malloc(s.n * 4); R->added = malloc(s.n * 4);
    R->rim_len = malloc(s.n * 4); R->area2 = malloc(s.n * 8);
    for (int64_t j = 0; j < s.n; j++) {
        const tok *p = s.arena + s.off[j]; int L = s.len[j], ok = 1;
        for (int q = 0; q < L; q++) if (c->priv[p[q]]) { ok = 0; break; }
        if (!ok) continue;
        memcpy(R->t + nt, p, L * sizeof(tok)); R->len[n] = L; R->added[n] = s.added[j];
        rim(c, p, L, &R->rim_len[n], &R->area2[n]); n++; nt += L;
    }
    R->n = n; R->ntok = nt; set_free(&s);
    return R;
}
void result_free(Result *R) { free(R->t); free(R->len); free(R->added); free(R->rim_len); free(R->area2); free(R); }
