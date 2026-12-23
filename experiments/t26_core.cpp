// Topic 26: the slow loops. Built and called by t26_turns.py through ctypes.
//
//   turn_solve   every turn's regularised game, unit by unit (optimistic magnetic mirror descent)
//   whole_mmd    the profile in which every infoset plays softmax(values / alpha)
//   whole_floor  the equilibrium of the game in which no action may be played less than d (alternating PDCFR+)
//
// Values are P1's, on a range of 2. An infoset's action values are averages over its histories, so they stay in that range too.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
using std::vector;
typedef int32_t i32;
typedef int64_t i64;
#define API extern "C" __declspec(dllexport)

static int find(vector<int>& p, int x) {
    while (p[x] != x) x = p[x] = p[p[x]];
    return x;
}

// ---- Newton's method for L = G(L), L log-probabilities in groups, G(L) = the normalised anchor + strength * action values under exp(L).
// eval(L, strength, out) writes G. The Jacobian is by differences; damped by halving until the residual (seen through the probabilities) falls
static bool lu_solve(vector<double>& M, vector<double>& b, int D) {
    for (int c = 0; c < D; c++) {
        int p = c;
        for (int i = c + 1; i < D; i++) if (std::fabs(M[i * D + c]) > std::fabs(M[p * D + c])) p = i;
        if (!(std::fabs(M[p * D + c]) > 1e-300)) return false;
        if (p != c) { for (int k = c; k < D; k++) std::swap(M[p * D + k], M[c * D + k]); std::swap(b[p], b[c]); }
        for (int i = c + 1; i < D; i++) {
            double f = M[i * D + c] / M[c * D + c];
            if (f == 0) continue;
            for (int k = c + 1; k < D; k++) M[i * D + k] -= f * M[c * D + k];
            b[i] -= f * b[c];
        }
    }
    for (int i = D - 1; i >= 0; i--) {
        for (int k = i + 1; k < D; k++) b[i] -= M[i * D + k] * b[k];
        b[i] /= M[i * D + i];
    }
    return true;
}

template <class E> static bool newton(vector<double>& L, double strength, E& eval, double tol, int most, long& evals) {
    int D = L.size();
    vector<double> g(D), g2(D), J(D * D), d(D), T(D);
    auto size = [&](const vector<double>& l, const vector<double>& G) {  // a difference counts by the larger of the two probabilities
        double w = 0;
        for (int i = 0; i < D; i++) w = std::max(w, std::fabs(std::exp(std::min(l[i], 1.0)) - std::exp(G[i])) + 1e-3 * std::fabs(l[i] - G[i]) * std::exp(std::min(std::max(l[i], G[i]), 0.0)));
        return w;
    };
    eval(L, strength, g), evals++;
    double r = size(L, g);
    for (int it = 0; it < most && r > tol; it++) {
        const double e = 1e-6;
        for (int k = 0; k < D; k++) {
            double old = L[k];
            L[k] = old + e, eval(L, strength, g2), L[k] = old;
            for (int i = 0; i < D; i++) J[i * D + k] = (i == k) - (g2[i] - g[i]) / e;
        }
        evals += D;
        for (int i = 0; i < D; i++) d[i] = g[i] - L[i];
        if (!lu_solve(J, d, D)) return false;
        double lam = 1; bool ok = false;
        for (int h = 0; h < 12; h++, lam /= 2) {
            for (int i = 0; i < D; i++) T[i] = std::min(L[i] + lam * d[i], 5.0);
            eval(T, strength, g2), evals++;
            double q = size(T, g2);
            if (std::isfinite(q) && q < r) { L = T, g = g2, r = q, ok = true; break; }
        }
        if (!ok) return false;
    }
    if (r > tol) return false;
    L = g;                                                              // normalised
    return true;
}

// from L (the solution at strength `from`) to `to`, with steps that adapt
template <class E> static bool follow_up(vector<double>& L, double from, double to, E& eval, double tol, long& evals) {
    double at = from, f = 2;
    for (int n = 0; n < 200 && at < to; n++) {
        double next = std::min(at * f, to);
        vector<double> T = L;
        if (newton(T, next, eval, tol, 12, evals)) L = T, at = next, f = std::min(f * f, 4.0);
        else { f = std::sqrt(f); if (f < 1.0005) return false; }
    }
    return at >= to;
}

// One set of turn games.
//   roots h: first mover pl[h] at infoset I[h]; the other player's class K[h] (-1: no opt-out); edges first[h]..first[h+1] into acts
//   acts:    reply infoset J (-1: no reply) and entries afirst[a]..afirst[a+1]; the act's slot is off[I] + its place
//   entries: v, P1's value after the turn. The entry's slot is off[J] + its place
//   wI, wJ:  weight of h at the first mover's and at the other player's infoset (or class)
// mode 0: both players anchored, no opt-out. mode 1 / 2: player 1 / 2 solves, the other may opt out.
// logA: log of the anchor per slot. pi0: the starting policy (for the opt-out values). out: the solved policy per slot.
// info: units, units above the tolerance, the largest gap, passes summed over units, largest passes, units that needed Newton's method
API void turn_solve(i32 H, const i32* pl, const i32* I, const i32* K, const i64* first, const i32* J, const i64* afirst, const double* v,
                    const double* wI, const double* wJ, i32 NI, const i64* off, const i32* nact, i32 NK, const double* logA, const double* pi0,
                    i32 mode, double eta, double lr, double tol, i32 iters, double* out, double* follow, double* info) {
    vector<int> uf(NI + NK);
    std::iota(uf.begin(), uf.end(), 0);
    auto join = [&](int a, int b) { a = find(uf, a), b = find(uf, b); if (a != b) uf[a] = b; };
    for (int h = 0; h < H; h++) {
        for (i64 a = first[h]; a < first[h + 1]; a++) if (J[a] >= 0) join(I[h], J[a]);
        if (mode && K[h] >= 0) join(I[h], NI + K[h]);
    }
    vector<int> order(H), key(H);
    for (int h = 0; h < H; h++) order[h] = h, key[h] = find(uf, I[h]);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key[a] < key[b]; });
    vector<int> li(NI, -1), lk(NK, -1);
    double worst = 0, sum = 0, most = 0; int units = 0, over = 0, newtons = 0;
    for (int k = 0; k < NK; k++) follow[k] = 0.5;                       // where nobody has a choice, opting out changes nothing
    for (int s0 = 0; s0 < H;) {
        int s1 = s0;
        while (s1 < H && key[order[s1]] == key[order[s0]]) s1++;
        // the unit: its infosets and classes
        vector<int> inf, cls;
        double lo = 1e300, hi = -1e300; bool choice = false;
        for (int t = s0; t < s1; t++) {
            int h = order[t];
            auto add = [&](int i) { if (li[i] < 0) { li[i] = inf.size(); inf.push_back(i); choice |= nact[i] > 1; } };
            add(I[h]);
            if (mode && K[h] >= 0 && lk[K[h]] < 0) lk[K[h]] = cls.size(), cls.push_back(K[h]);
            for (i64 a = first[h]; a < first[h + 1]; a++) {
                if (J[a] >= 0) add(J[a]);
                for (i64 e = afirst[a]; e < afirst[a + 1]; e++) lo = std::min(lo, v[e]), hi = std::max(hi, v[e]);
            }
        }
        int n = inf.size(), m = cls.size();
        if (choice) {
            units++;
            vector<int> at(n + 1, 0);
            for (int i = 0; i < n; i++) at[i + 1] = at[i] + nact[inf[i]];
            int S = at[n];
            vector<double> A(S), L(S), x(S), q(S), Q(S), P(S), bL(S), avg(S, 0.0);
            vector<double> nn(n), KL(n), gap(n);
            // class logits: following (0) and opting out (1)
            vector<double> cL(2 * m, std::log(0.5)), F(m, 0.5), cQ(2 * m, 0.0), cP(2 * m), U(m, 0.0), V(m), cn(m, 0.0), cF(m, 0.5), cavg(m, 0.0);
            for (int i = 0; i < n; i++) for (int k = 0; k < nact[inf[i]]; k++) A[at[i] + k] = logA[off[inf[i]] + k];
            L = A;
            // the opt-out's value: the opponent's value of the starting policy at each of its histories
            if (mode) for (int t = s0; t < s1; t++) {
                int h = order[t]; if (K[h] < 0) continue;
                int solver = mode - 1, c = lk[K[h]];
                double u = 0;
                for (i64 a = first[h]; a < first[h + 1]; a++) {
                    double p = pi0[off[I[h]] + (a - first[h])];
                    for (i64 e = afirst[a]; e < afirst[a + 1]; e++) u += p * (J[a] >= 0 ? pi0[off[J[a]] + (e - afirst[a])] : 1.0) * v[e];
                }
                double w = pl[h] == solver ? wJ[h] : wI[h];
                U[c] += w * (solver == 0 ? -u : u), cn[c] += w;
            }
            for (int c = 0; c < m; c++) if (cn[c] > 0) U[c] /= cn[c];
            auto values = [&]() {
                std::fill(q.begin(), q.end(), 0.0), std::fill(nn.begin(), nn.end(), 0.0), std::fill(V.begin(), V.end(), 0.0);
                for (int i = 0; i < n; i++) {
                    double k = 0;
                    for (int s = at[i]; s < at[i + 1]; s++) if (x[s] > 0) k += x[s] * (L[s] - A[s]);
                    KL[i] = k;
                }
                for (int t = s0; t < s1; t++) {
                    int h = order[t], p = pl[h], i = li[I[h]], c = mode && K[h] >= 0 ? lk[K[h]] : -1;
                    double sg = p == 0 ? 1 : -1, acc = 0;
                    double f = c < 0 ? 1 : F[c];
                    bool lead = mode && p == mode - 1;                  // the solving player moves first
                    double fI = lead ? f : 1;                           // how much of h the first mover still faces
                    nn[i] += wI[h];
                    for (i64 a = first[h]; a < first[h + 1]; a++) {
                        int sa = at[i] + (a - first[h]);
                        if (J[a] >= 0) {
                            int j = li[J[a]]; double r = 0, w, wn;
                            if (lead || c < 0) w = wn = wJ[h] * x[sa];
                            else w = wJ[h] * f * x[sa], wn = w + wJ[h] * (1 - f) * pi0[off[I[h]] + (a - first[h])];
                            for (i64 e = afirst[a]; e < afirst[a + 1]; e++) {
                                int sb = at[j] + (e - afirst[a]);
                                r += x[sb] * v[e], q[sb] -= w * sg * v[e];
                            }
                            nn[j] += wn;
                            q[sa] += wI[h] * fI * sg * r;
                            acc += x[sa] * (-sg * r - KL[j] / eta);
                        } else {
                            q[sa] += wI[h] * fI * sg * v[afirst[a]];
                            acc -= x[sa] * sg * v[afirst[a]];
                        }
                    }
                    if (lead && c >= 0) V[c] += wJ[h] * acc;
                }
                for (int i = 0; i < n; i++) for (int s = at[i]; s < at[i + 1]; s++) q[s] = nn[i] > 0 ? q[s] / nn[i] : 0;
                if (m) for (int t = s0; t < s1; t++) {                   // the opponent moves first: its class is its infoset
                    int h = order[t]; if (K[h] < 0 || pl[h] == mode - 1) continue;
                    int i = li[I[h]], c = lk[K[h]];
                    double z = -KL[i] / eta;
                    for (int s = at[i]; s < at[i + 1]; s++) z += x[s] * q[s];
                    V[c] = z * cn[c];
                }
                for (int c = 0; c < m; c++) cQ[2 * c] = cn[c] > 0 ? V[c] / cn[c] : 0, cQ[2 * c + 1] = cn[c] > 0 ? U[c] : 0;
            };
            auto worst_gap = [&]() {
                double g = 0;
                for (int i = 0; i < n; i++) if (nn[i] > 0) {
                    double z = -1e300, now = -KL[i] / eta, t = 0;
                    for (int s = at[i]; s < at[i + 1]; s++) z = std::max(z, A[s] + eta * q[s]), now += x[s] * q[s];
                    for (int s = at[i]; s < at[i + 1]; s++) t += std::exp(A[s] + eta * q[s] - z);
                    g = std::max(g, (std::log(t) + z) / eta - now);
                }
                for (int c = 0; c < m; c++) if (cn[c] > 0) {
                    double a = std::log(0.5) + eta * cQ[2 * c], b = std::log(0.5) + eta * cQ[2 * c + 1], z = std::max(a, b);
                    double f = F[c], kl = (f > 0 ? f * (cL[2 * c] - std::log(0.5)) : 0) + (f < 1 ? (1 - f) * (cL[2 * c + 1] - std::log(0.5)) : 0);
                    g = std::max(g, (std::log(std::exp(a - z) + std::exp(b - z)) + z) / eta - (f * cQ[2 * c] + (1 - f) * cQ[2 * c + 1] - kl / eta));
                }
                return g;
            };
            auto play = [&]() {
                for (int s = 0; s < S; s++) x[s] = std::exp(L[s]);
                for (int c = 0; c < m; c++) F[c] = std::exp(cL[2 * c]);
            };
            double step = lr / std::max(hi - lo, 1e-4), least = step / 1024, prev = 1e300, best = 1e300; int it = 0;
            play(); values(); P = q; cP = cQ; bL = L; cF = F;
            best = worst_gap();
            const int every = 20;
            int since = 0;
            while (it < iters && best >= tol && since < 1500) {
                since++;
                it++;
                double d = 1 + step / eta;
                for (int i = 0; i < n; i++) {
                    double z = -1e300, t = 0;
                    for (int s = at[i]; s < at[i + 1]; s++) L[s] = (L[s] + step * (2 * q[s] - P[s]) + step / eta * A[s]) / d, z = std::max(z, L[s]);
                    for (int s = at[i]; s < at[i + 1]; s++) t += std::exp(L[s] - z);
                    t = z + std::log(t);
                    for (int s = at[i]; s < at[i + 1]; s++) L[s] -= t;
                }
                for (int c = 0; c < m; c++) {
                    for (int k = 0; k < 2; k++) cL[2 * c + k] = (cL[2 * c + k] + step * (2 * cQ[2 * c + k] - cP[2 * c + k]) + step / eta * std::log(0.5)) / d;
                    double z = std::max(cL[2 * c], cL[2 * c + 1]), t = z + std::log(std::exp(cL[2 * c] - z) + std::exp(cL[2 * c + 1] - z));
                    cL[2 * c] -= t, cL[2 * c + 1] -= t;
                }
                play(); P = q; cP = cQ; values();
                if (it % every == 0) {
                    double g = worst_gap();
                    if (g < 0.5 * best) since = 0;
                    if (g < best) best = g, bL = L, cF = F;
                    if (it % 400 == 0) { if (g > prev) step = std::max(step / 2, least); prev = g; }
                }
            }
            if (best >= tol) {                                          // Newton from the anchor, raising eta
                newtons++;
                int D = S + 2 * m;
                auto eval = [&](const vector<double>& l, double e, vector<double>& G) {
                    double keep = eta;
                    eta = e;
                    for (int s = 0; s < S; s++) L[s] = l[s];
                    for (int c = 0; c < 2 * m; c++) cL[c] = l[S + c];
                    play(), values();
                    auto norm = [&](int a, int b, auto get) {
                        double z = -1e300, t = 0;
                        for (int s = a; s < b; s++) G[s] = get(s), z = std::max(z, G[s]);
                        for (int s = a; s < b; s++) t += std::exp(G[s] - z);
                        t = z + std::log(t);
                        for (int s = a; s < b; s++) G[s] -= t;
                    };
                    for (int i = 0; i < n; i++) norm(at[i], at[i + 1], [&](int s) { return A[s] + e * q[s]; });
                    for (int c = 0; c < m; c++) norm(S + 2 * c, S + 2 * c + 2, [&](int s) { return e * cQ[s - S]; });
                    eta = keep;
                };
                vector<double> l(D);
                for (int s = 0; s < S; s++) l[s] = A[s];
                for (int c = 0; c < 2 * m; c++) l[S + c] = std::log(0.5);
                long evals = 0;
                double e0 = std::min(0.1, eta);
                if (newton(l, e0, eval, 1e-11, 30, evals) && follow_up(l, e0, eta, eval, 1e-11, evals)) {
                    vector<double> G(D);
                    eval(l, eta, G);
                    for (int s = 0; s < S; s++) L[s] = l[s];
                    for (int c = 0; c < 2 * m; c++) cL[c] = l[S + c];
                    play(), values();
                    double g = worst_gap();
                    if (g < best) best = g, bL = L, cF = F;
                }
                it += evals;
            }
            for (int i = 0; i < n; i++) for (int k = 0; k < nact[inf[i]]; k++) out[off[inf[i]] + k] = std::exp(bL[at[i] + k]);
            for (int c = 0; c < m; c++) follow[cls[c]] = cF[c];
            worst = std::max(worst, best), over += best >= tol, sum += it, most = std::max(most, (double)it);
        }
        for (int i : inf) li[i] = -1;
        for (int c : cls) lk[c] = -1;
        s0 = s1;
    }
    info[0] = units, info[1] = over, info[2] = worst, info[3] = sum, info[4] = most, info[5] = newtons;
}

// ---- whole games. Nodes are numbered so that children come after their parents; kind 0 leaf, 1 chance, 2 / 3 player 1 / 2
struct Whole {
    i32 n; const i32 *kind, *inf; const i64* first; const i32* child; const double *prob, *value; i32 NI; const i64* off; const i32* nact;
    vector<double> c, r1, r2, u;
    // player p's counterfactual action values and the opponent's reach per infoset, against x
    void pass(const double* x, int p, double* q, double* o, double* own) {
        c.resize(n), r1.resize(n), r2.resize(n), u.resize(n);
        c[0] = r1[0] = r2[0] = 1;
        for (int i = 0; i < n; i++) for (i64 e = first[i]; e < first[i + 1]; e++) {
            double f = kind[i] == 1 ? prob[e] : x[off[inf[i]] + (e - first[i])]; int k = child[e];
            c[k] = c[i] * (kind[i] == 1 ? f : 1), r1[k] = r1[i] * (kind[i] == 2 ? f : 1), r2[k] = r2[i] * (kind[i] == 3 ? f : 1);
        }
        std::fill(q, q + off[NI], 0.0), std::fill(o, o + NI, 0.0);
        for (int i = n - 1; i >= 0; i--) {
            if (kind[i] == 0) { u[i] = value[i]; continue; }
            double s = 0;
            for (i64 e = first[i]; e < first[i + 1]; e++) s += (kind[i] == 1 ? prob[e] : x[off[inf[i]] + (e - first[i])]) * u[child[e]];
            u[i] = s;
            if (kind[i] == 2 + p) {
                double w = c[i] * (p == 0 ? r2[i] : r1[i]), sg = p == 0 ? 1 : -1;
                o[inf[i]] += w, own[inf[i]] = p == 0 ? r1[i] : r2[i];
                for (i64 e = first[i]; e < first[i + 1]; e++) q[off[inf[i]] + (e - first[i])] += w * sg * u[child[e]];
            }
        }
    }
};

// the softmax(values / alpha) profile, by Newton's method from a high temperature down; info: 1 if it got there, how far x is from its own
// response (largest difference of a probability), evaluations
API void whole_mmd(i32 n, const i32* kind, const i32* inf, const i64* first, const i32* child, const double* prob, const double* value, i32 NI,
                   const i64* off, const i32* nact, const i32* player, double alpha, double* x, double* info) {
    Whole g{n, kind, inf, first, child, prob, value, NI, off, nact, {}, {}, {}, {}};
    i64 S = off[NI];
    vector<double> q(S), o(NI), own(NI), y(S);
    auto eval = [&](const vector<double>& l, double e, vector<double>& G) {
        for (i64 s = 0; s < S; s++) y[s] = std::exp(l[s]);
        for (int p = 0; p < 2; p++) {
            g.pass(y.data(), p, q.data(), o.data(), own.data());
            for (int i = 0; i < NI; i++) if (player[i] == p) {
                double z = -1e300, t = 0; int A = nact[i];
                for (int k = 0; k < A; k++) { double& a = G[off[i] + k]; a = o[i] > 0 ? e * q[off[i] + k] / o[i] : 0, z = std::max(z, a); }
                for (int k = 0; k < A; k++) t += std::exp(G[off[i] + k] - z);
                t = z + std::log(t);
                for (int k = 0; k < A; k++) G[off[i] + k] -= t;
            }
        }
    };
    vector<double> l(S), G(S); long evals = 0;
    for (i64 s = 0; s < S; s++) l[s] = std::log(x[s]);
    bool ok = newton(l, 0.1, eval, 1e-11, 30, evals) && follow_up(l, 0.1, 1 / alpha, eval, 1e-11, evals);
    eval(l, 1 / alpha, G);
    double w = 0;
    for (i64 s = 0; s < S; s++) x[s] = std::exp(l[s]), w = std::max(w, std::fabs(x[s] - std::exp(G[s])));
    info[0] = ok, info[1] = w, info[2] = evals;
}

// alternating PDCFR+ (alpha 2.3) on the part of each strategy above d per action; average weighted by t^3 and own reach
// last: where to start and the final iterate, avg: the average. warm: the start's regret sums are its strategy times the opponent's reach
API void whole_floor(i32 n, const i32* kind, const i32* inf, const i64* first, const i32* child, const double* prob, const double* value, i32 NI,
                     const i64* off, const i32* nact, const i32* player, double d, i32 iters, i32 warm, double* last, double* avg) {
    Whole g{n, kind, inf, first, child, prob, value, NI, off, nact, {}, {}, {}, {}};
    i64 S = off[NI];
    vector<double> R(S, 0.0), q(S), o(NI), own(NI), T(S, 0.0), x(last, last + S);
    if (warm) for (int p = 0; p < 2; p++) {
        g.pass(x.data(), p, q.data(), o.data(), own.data());
        for (int i = 0; i < NI; i++) if (player[i] == p)
            for (int k = 0; k < nact[i]; k++) R[off[i] + k] = std::max(x[off[i] + k] - d, 0.0) / (1 - nact[i] * d) * o[i];
    }
    for (int t = 1; t <= iters; t++) {
        double f = std::pow(t - 1, 2.3); f = f / (f + 1);
        for (int p = 0; p < 2; p++) {
            g.pass(x.data(), p, q.data(), o.data(), own.data());
            for (int i = 0; i < NI; i++) if (player[i] == p) {
                int A = nact[i]; double free_ = 1 - A * d, v = 0, s = 0; double *a = &q[off[i]], *r = &R[off[i]], *y = &x[off[i]];
                double w = std::pow((double)t / iters, 3) * own[i];
                for (int k = 0; k < A; k++) T[off[i] + k] += w * y[k], v += (y[k] - d) / free_ * a[k];
                for (int k = 0; k < A; k++) a[k] -= v, r[k] = std::max(r[k] * f + a[k], 0.0), s += std::max(r[k] + a[k], 0.0);
                for (int k = 0; k < A; k++) y[k] = d + free_ * (s > 0 ? std::max(r[k] + a[k], 0.0) / s : 1.0 / A);
            }
        }
    }
    for (int i = 0; i < NI; i++) {
        double s = 0; int A = nact[i];
        for (int k = 0; k < A; k++) s += T[off[i] + k];
        for (int k = 0; k < A; k++) avg[off[i] + k] = s > 0 ? T[off[i] + k] / s : 1.0 / A, last[off[i] + k] = x[off[i] + k];
    }
}
