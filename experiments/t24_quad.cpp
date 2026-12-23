// Topic 24: PDCFR+ on a lab tree file in float, double or quadruple precision, written apart from the lab
//
//   g++ -O3 -march=native -static -o t24_quad.exe t24_quad.cpp -lquadmath
//   t24_quad run  f|d|q TREE STEPS AT,AT,.. [DUMP]   CSV: step, which (avg | last), NashConv, player 1's and player 2's gain,
//                                              each split into histories where every hint was right and where one was wrong
//                                              DUMP: strategies at the last step, avg then last, as doubles in action order
//   t24_quad eval TREE STRATEGY...             the same row (in quadruple precision) for strategies given as doubles
//
// The rule: regrets discounted by (t-1)^2.3 / ((t-1)^2.3 + 1), floored at 0, the last pass's regrets as the prediction, player 1
// first, player 2 against player 1's new strategy, averages weighted by t^5. A wrong hint is an edge of a chance node whose
// probability is under half its node's largest (the deals and the public cards are uniform in the games used here).
#include <quadmath.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <windows.h>
using namespace std;
typedef __float128 quad;

struct Tree {
    vector<uint8_t> kind; vector<uint32_t> edges, info, first, child; vector<double> value, chance; vector<uint8_t> who; vector<uint64_t> key;
    vector<int> depth, order, at, count; vector<char> wrong; int actions = 0;
    template <class V> static V get(FILE* f) { V v; if (fread(&v, sizeof v, 1, f) != 1) { fprintf(stderr, "short file\n"); exit(2); } return v; }
    Tree(const char* path) {
        FILE* f = fopen(path, "rb"); char m[8];
        if (!f || fread(m, 1, 8, f) != 8 || memcmp(m, "CFRTREE1", 8)) { fprintf(stderr, "not a tree: %s\n", path); exit(2); }
        uint64_t nl = get<uint64_t>(f), n = get<uint64_t>(f), ne = get<uint64_t>(f), ni = get<uint64_t>(f);
        fseek(f, (long)nl, SEEK_CUR);
        uint32_t e = 0;
        for (uint64_t i = 0; i < n; i++) { kind.push_back(get<uint8_t>(f)); edges.push_back(get<uint32_t>(f)); info.push_back(get<uint32_t>(f)); value.push_back(get<double>(f)); first.push_back(e); e += edges.back(); }
        for (uint64_t i = 0; i < ne; i++) child.push_back(get<uint32_t>(f));
        for (uint64_t i = 0; i < ne; i++) chance.push_back(get<double>(f));
        for (uint64_t i = 0; i < ni; i++) who.push_back(get<uint8_t>(f));
        for (uint64_t i = 0; i < ni; i++) key.push_back(get<uint64_t>(f));
        fclose(f);
        depth.assign(n, 0); wrong.assign(n, 0); count.assign(ni, 0); at.assign(ni, 0);
        // breadth first: parents before children
        order.push_back(0);
        for (size_t q = 0; q < order.size(); q++) {
            int i = order[q]; double top = 0;
            for (uint32_t k = 0; k < edges[i]; k++) if (kind[i] == 1 && chance[first[i] + k] > top) top = chance[first[i] + k];
            for (uint32_t k = 0; k < edges[i]; k++) { int c = child[first[i] + k]; depth[c] = depth[i] + 1; wrong[c] = wrong[i] || (kind[i] == 1 && chance[first[i] + k] < 0.5 * top); order.push_back(c); }
            if (kind[i] >= 2) count[info[i]] = edges[i];
        }
        for (uint64_t j = 0; j < ni; j++) { at[j] = actions; actions += count[j]; }
    }
};

template <class T> struct Solver {
    const Tree& g; size_t n; vector<T> pay, prob, R, m, sum, own, reach, val, tot; vector<int> pick;
    Solver(const Tree& t) : g(t), n(t.kind.size()), R(t.actions, 0), m(t.actions, 0), sum(t.actions, 0), own(n), reach(n), val(n), tot(t.actions), pick(t.count.size()) {
        // chance's probabilities add up to 1 in T too; NOISE=seed:size multiplies each payoff by 1 + size * (a number in -1..1), which breaks ties
        const char* e = getenv("NOISE"); double size = 0; if (e) { srand(atoi(e)); size = atof(strchr(e, ':') + 1); }
        for (size_t i = 0; i < n; i++) pay.push_back(T(t.value[i]) * (T(1) + T(size) * T(2.0 * rand() / RAND_MAX - 1)));
        prob.assign(t.child.size(), T(0));
        for (size_t i = 0; i < n; i++) if (t.kind[i] == 1) { T z = 0; for (uint32_t k = 0; k < t.edges[i]; k++) z += T(t.chance[t.first[i] + k]); for (uint32_t k = 0; k < t.edges[i]; k++) prob[t.first[i] + k] = T(t.chance[t.first[i] + k]) / z; }
    }
    // the strategy the regrets and the prediction give, the regrets discounted as pass t + 1 does it when it begins (t = 0: not)
    vector<T> play(long t) {
        vector<T> s(g.actions); double x = pow((double)t, 2.3); T f = t > 0 ? T(x / (x + 1)) : T(1);
        for (size_t j = 0; j < g.count.size(); j++) {
            T z = 0; int a = g.at[j], c = g.count[j];
            for (int k = a; k < a + c; k++) { s[k] = R[k] * f + m[k]; if (s[k] < 0) s[k] = 0; z += s[k]; }
            for (int k = a; k < a + c; k++) s[k] = z > 0 ? s[k] / z : T(1) / T(c);
        }
        return s;
    }
    // values for player p, weighted by chance's and the other's reach; best: p best-responds. cls 0: all, 1: right hints only, 2: wrong
    T value(const vector<T>& s, int p, bool best, int cls) {
        reach[0] = 1;
        for (int i : g.order) for (uint32_t k = 0; k < g.edges[i]; k++) {
            T w = g.kind[i] == 1 ? prob[g.first[i] + k] : g.kind[i] == 2 + p ? T(1) : s[g.at[g.info[i]] + k];
            reach[g.child[g.first[i] + k]] = reach[i] * w;
        }
        if (best && cls == 0) fill(tot.begin(), tot.end(), T(0));
        size_t q = n;
        while (q > 0) {
            // one level at a time, so that an infoset's best action is known before its nodes take their values
            size_t b = q; int d = g.depth[g.order[q - 1]];
            while (b > 0 && g.depth[g.order[b - 1]] == d) b--;
            if (best && cls == 0) {
                for (size_t r = b; r < q; r++) { int i = g.order[r]; if (g.kind[i] == 2 + p) for (uint32_t k = 0; k < g.edges[i]; k++) tot[g.at[g.info[i]] + k] += val[g.child[g.first[i] + k]]; }
                for (size_t r = b; r < q; r++) { int i = g.order[r]; if (g.kind[i] == 2 + p) { int a = g.at[g.info[i]], w = 0; for (uint32_t k = 1; k < g.edges[i]; k++) if (tot[a + k] > tot[a + w]) w = k; pick[g.info[i]] = w; } }
            }
            for (size_t r = b; r < q; r++) {
                int i = g.order[r]; T v = 0; uint32_t f = g.first[i];
                if (g.kind[i] == 0) v = (cls == 0 || (cls == 2) == (bool)g.wrong[i]) ? reach[i] * (p == 0 ? pay[i] : -pay[i]) : T(0);
                else if (g.kind[i] == 2 + p) { if (best) v = val[g.child[f + pick[g.info[i]]]]; else for (uint32_t k = 0; k < g.edges[i]; k++) v += s[g.at[g.info[i]] + k] * val[g.child[f + k]]; }
                else for (uint32_t k = 0; k < g.edges[i]; k++) v += val[g.child[f + k]];
                val[i] = v;
            }
            q = b;
        }
        return val[0];
    }
    void row(const char* what, long step, const vector<T>& s) {
        T a[2][3];
        for (int p = 0; p < 2; p++) for (int c = 0; c < 3; c++) { T b = value(s, p, true, c); a[p][c] = b - value(s, p, false, c); }
        printf("%ld,%s,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e\n", step, what, (double)(a[0][0] + a[1][0]), (double)a[0][0], (double)a[1][0], (double)a[0][1], (double)a[0][2], (double)a[1][1], (double)a[1][2]);
        fflush(stdout);
    }
    void pass(int p, vector<T>& s, long t) {
        value(s, p, false, 0);
        vector<T> r(g.actions, T(0)), base(g.count.size(), T(0));
        for (size_t i = 0; i < n; i++) if (g.kind[i] == 2 + p) { int j = g.info[i]; base[j] += val[i]; for (uint32_t k = 0; k < g.edges[i]; k++) r[g.at[j] + k] += val[g.child[g.first[i] + k]]; }
        double x = pow((double)(t - 1), 2.3); T f = t > 1 ? T(x / (x + 1)) : T(1);
        for (size_t j = 0; j < g.count.size(); j++) if (g.who[j] == p) for (int k = g.at[j]; k < g.at[j] + g.count[j]; k++) { m[k] = r[k] - base[j]; R[k] = R[k] * f + m[k]; if (R[k] < 0) R[k] = 0; }
    }
    void run(long steps, const vector<long>& at, const char* dump) {
        size_t next = 0; vector<T> s = play(0), avg(g.actions);
        for (long t = 1; t <= steps; t++) {
            // the average takes the strategies played in pass t, weighted by the player's own reach
            T w = T(pow((double)t, 5));
            for (int p = 0; p < 2; p++) {
                own[0] = 1;
                for (int i : g.order) for (uint32_t k = 0; k < g.edges[i]; k++) own[g.child[g.first[i] + k]] = own[i] * (g.kind[i] == 2 + p ? s[g.at[g.info[i]] + k] : T(1));
                vector<char> seen(g.count.size(), 0);
                for (int i : g.order) if (g.kind[i] == 2 + p && !seen[g.info[i]]) { seen[g.info[i]] = 1; for (uint32_t k = 0; k < g.edges[i]; k++) sum[g.at[g.info[i]] + k] += w * own[i] * s[g.at[g.info[i]] + k]; }
                pass(p, s, t);
                vector<T> u = play(0); // player 2 answers this one within the pass
                for (size_t j = 0; j < g.count.size(); j++) if (g.who[j] == p) for (int k = g.at[j]; k < g.at[j] + g.count[j]; k++) s[k] = u[k];
            }
            s = play(t);
            if ((next < at.size() && t == at[next]) || t == steps) {
                next++;
                for (size_t j = 0; j < g.count.size(); j++) { T z = 0; for (int k = g.at[j]; k < g.at[j] + g.count[j]; k++) z += sum[k]; for (int k = g.at[j]; k < g.at[j] + g.count[j]; k++) avg[k] = z > 0 ? sum[k] / z : T(1) / T(g.count[j]); }
                row("avg", t, avg); row("last", t, s);
                if (t == steps && dump) { FILE* f = fopen(dump, "wb"); for (auto* q : {&avg, &s}) for (T v : *q) { double d = (double)v; fwrite(&d, 8, 1, f); } fclose(f); }
            }
        }
    }
};

template <class T> void start(char** v, int c) {
    Tree g(v[3]); vector<long> at; for (char* q = strtok(v[5], ","); q; q = strtok(nullptr, ",")) at.push_back(atol(q));
    Solver<T>(g).run(atol(v[4]), at, c > 6 ? v[6] : nullptr);
}
int main(int c, char** v) {
    SetPriorityClass(GetCurrentProcess(), IDLE_PRIORITY_CLASS); // other sessions share the machine
    printf("step,which,nash,gain1,gain2,gain1_right,gain1_wrong,gain2_right,gain2_wrong\n");
    if (c > 5 && !strcmp(v[1], "run")) { if (*v[2] == 'f') start<float>(v, c); else if (*v[2] == 'd') start<double>(v, c); else start<quad>(v, c); return 0; }
    if (c > 3 && !strcmp(v[1], "eval")) {
        Tree g(v[2]); Solver<quad> s(g);
        for (int k = 3; k < c; k++) { FILE* f = fopen(v[k], "rb"); if (!f) return 2; vector<quad> x; double d; while ((int)x.size() < g.actions && fread(&d, 8, 1, f) == 1) x.push_back(d); fclose(f); s.row("given", k - 3, x); }
        return 0;
    }
    return 1;
}
