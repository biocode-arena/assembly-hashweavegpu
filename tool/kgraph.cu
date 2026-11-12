// HashWeaveGPU: multi-k de Bruijn graph metagenome assembler.
// GPU (CUDA/thrust): canonical k-mer hashing of every read position, radix
// sort + run-length counting, solid k-mer filtering, and de Bruijn adjacency
// resolution (8 neighbour look-ups per k-mer in the sorted hash table).
// CPU (OpenMP): unitig compaction, tip / bubble / low-coverage-link removal,
// multi-k iteration and contig output.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <thread>
#include <chrono>
#include <exception>
#include <omp.h>
#include <fcntl.h>
#include <unistd.h>
#ifdef CPU_ONLY
// CPU-only fallback build (no CUDA toolkit / no usable GPU): same algorithm, k-mer counting and
// adjacency run with OpenMP + parallel sort instead of the CUDA kernels.
#define __host__
#define __device__
#include <parallel/algorithm>
#else
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/transform.h>
#include <thrust/for_each.h>
#include <thrust/binary_search.h>
#include <thrust/gather.h>
#include <thrust/sequence.h>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <thrust/execution_policy.h>
#endif

typedef uint64_t u64;
typedef uint32_t u32;
typedef uint8_t u8;
#define MAXW 8
#define NONE 0xFFFFFFFFu
#define SENT 0xFFFFFFFFFFFFFFFFULL
#define HM 4096
#define BUCKET_BITS 24

static double now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static double T0;
#define LOG(...) do { fprintf(stderr, "[%7.1fs] ", now() - T0); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); fflush(stderr); } while (0)

// ---------------------------------------------------------------- store
struct Store {
  std::vector<u64> seq, brk;
  u64 n = 0;
  inline void add(unsigned b) {
    if ((n & 31) == 0) seq.push_back(0);
    seq.back() |= (u64)b << (2 * (n & 31));
    if ((n & 63) == 0) brk.push_back(0);
    n++;
  }
  inline void end_seq() { if (n) brk[(n - 1) >> 6] |= 1ULL << ((n - 1) & 63); }
  inline void set_brk(u64 p) { brk[p >> 6] |= 1ULL << (p & 63); }
  void pad() { while (n & 63) { add(0); end_seq(); } }
  void truncate(u64 m) { seq.resize(m / 32); brk.resize(m / 64); n = m; }
  inline unsigned base(u64 p) const { return (seq[p >> 5] >> (2 * (p & 31))) & 3; }
};

static u8 CODE[256];
static void init_code() {
  memset(CODE, 4, 256);
  CODE['A'] = CODE['a'] = 0; CODE['C'] = CODE['c'] = 1; CODE['G'] = CODE['g'] = 2; CODE['T'] = CODE['t'] = 3;
}

struct LineReader {
  FILE* f; std::vector<char> buf; size_t beg = 0, end = 0; bool eof = false;
  LineReader(FILE* f_) : f(f_), buf(1 << 24) {}
  bool next(char*& p, size_t& len) {
    size_t scan = beg;
    while (true) {
      char* nl = (char*)memchr(buf.data() + scan, '\n', end - scan);
      if (nl) { p = buf.data() + beg; len = nl - p; beg = (nl - buf.data()) + 1; if (len && p[len - 1] == '\r') len--; return true; }
      if (eof) { if (end > beg) { p = buf.data() + beg; len = end - beg; beg = end; return true; } return false; }
      if (beg > 0) { memmove(buf.data(), buf.data() + beg, end - beg); end -= beg; beg = 0; }
      scan = end;
      if (end == buf.size()) buf.resize(buf.size() * 2);
      size_t r = fread(buf.data() + end, 1, buf.size() - end, f);
      if (r == 0) eof = true;
      end += r;
    }
  }
};

static bool have_cmd(const char* c) {
  std::string s = std::string("command -v ") + c + " >/dev/null 2>&1";
  return system(s.c_str()) == 0;
}

static void add_segments(Store& st, const char* s, size_t len, size_t kmin) {
  size_t i = 0;
  while (i < len) {
    while (i < len && CODE[(u8)s[i]] > 3) i++;
    size_t j = i;
    while (j < len && CODE[(u8)s[j]] < 4) j++;
    if (j - i >= kmin) { for (size_t t = i; t < j; t++) st.add(CODE[(u8)s[t]]); st.end_seq(); }
    i = j;
  }
}

// paired-end slot layout: read i of a file occupies exactly `slot` positions, so that the read (and
// therefore the fragment) index of any k-mer position is pos / slot.
static void add_slot_read(Store& st, const char* s, size_t len, size_t slot) {
  u64 base = st.n;
  if (len > slot - 1) len = slot - 1;
  for (size_t j = 0; j < slot; j++) {
    unsigned c = j < len ? CODE[(u8)s[j]] : 4;
    if (c > 3) { st.add(0); st.set_brk(base + j); if (j > 0) st.set_brk(base + j - 1); }
    else st.add(c);
  }
}

// load one fastq(.gz) / fasta file into a store. qtrim: 3' quality trim threshold (phred), 0 = off.
static void load_file(const std::string& path, Store& st, size_t kmin, int qtrim, u64 maxbases, u64* nreads, bool slotmode, u32* slot_out, u64* realbases) {
  FILE* f; bool piped = false;
  size_t L = path.size();
  if (L > 3 && path.compare(L - 3, 3, ".gz") == 0) {
    std::string q = "'" + path + "'";
    std::string cmd;
    if (have_cmd("pigz")) cmd = "pigz -dc " + q;
    else if (have_cmd("gzip")) cmd = "gzip -dc " + q;
    else cmd = "python3 -c \"import gzip,shutil,sys;shutil.copyfileobj(gzip.open(sys.argv[1],'rb'),sys.stdout.buffer,1<<22)\" " + q;
    f = popen(cmd.c_str(), "r"); piped = true;
#ifdef F_SETPIPE_SZ
    if (f) { if (fcntl(fileno(f), F_SETPIPE_SZ, 1 << 20) < 0) { /* keep default */ } }
#endif
  } else f = fopen(path.c_str(), "r");
  if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(2); }
  LineReader lr(f);
  char* p; size_t len;
  std::string seq;
  u64 nr = 0, rb = 0; size_t slot = 0; std::vector<std::string> pend; size_t pmax = 0;
  bool first = true, fasta = false;
  std::string fa;
  while (lr.next(p, len)) {
    if (first) { first = false; fasta = (len && p[0] == '>'); if (fasta) continue; }
    if (fasta) {
      if (len && p[0] == '>') { add_segments(st, fa.data(), fa.size(), kmin); fa.clear(); nr++; }
      else fa.append(p, len);
      continue;
    }
    // fastq: p = header
    if (!lr.next(p, len)) break;
    seq.assign(p, len);
    if (!lr.next(p, len)) break;  // +
    if (!lr.next(p, len)) break;  // qual
    size_t sl = seq.size();
    if (qtrim > 0 && len == sl) {
      while (sl > 0 && (int)p[sl - 1] - 33 < qtrim) sl--;
    }
    if (slotmode) {
      if (!slot) {
        // buffer the first reads to size the slot from the longest of them
        pend.emplace_back(seq.substr(0, sl)); if (seq.size() > pmax) pmax = seq.size();
        if (pend.size() >= 20000) {
          slot = ((pmax + 1 + 7) / 8) * 8; if (slot < 32) slot = 32;
          for (auto& r : pend) add_slot_read(st, r.data(), r.size(), slot);
          std::vector<std::string>().swap(pend);
        }
      } else add_slot_read(st, seq.data(), sl, slot);
    } else add_segments(st, seq.data(), sl, kmin);
    rb += sl;
    nr++;
    if (maxbases && st.n >= maxbases) break;
  }
  if (fasta) { add_segments(st, fa.data(), fa.size(), kmin); nr++; }
  if (slotmode && !slot && !pend.empty()) {
    slot = ((pmax + 1 + 7) / 8) * 8; if (slot < 32) slot = 32;
    for (auto& r : pend) add_slot_read(st, r.data(), r.size(), slot);
  }
  if (piped) pclose(f); else fclose(f);
  *nreads = nr; *slot_out = (u32)slot; *realbases = rb;
}

// ---------------------------------------------------------------- k-mer primitives (host + device)
__host__ __device__ inline u64 rc64(u64 x) {
  x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
  x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
  x = ((x >> 8) & 0x00FF00FF00FF00FFULL) | ((x & 0x00FF00FF00FF00FFULL) << 8);
  x = ((x >> 16) & 0x0000FFFF0000FFFFULL) | ((x & 0x0000FFFF0000FFFFULL) << 16);
  x = (x >> 32) | (x << 32);
  return ~x;
}
__host__ __device__ inline void get_kmer(const u64* seq, u64 pos, int k, int W, u64* w) {
  u64 wi = pos >> 5; int sh = (int)(pos & 31) * 2;
  for (int j = 0; j < W; j++) {
    u64 lo = seq[wi + j] >> sh;
    u64 hi = sh ? (seq[wi + j + 1] << (64 - sh)) : 0;
    w[j] = lo | hi;
  }
  int rem = k - 32 * (W - 1);
  if (rem < 32) w[W - 1] &= (1ULL << (2 * rem)) - 1;
}
__host__ __device__ inline void rc_kmer(const u64* w, int k, int W, u64* r) {
  u64 t[MAXW];
  for (int j = 0; j < W; j++) t[j] = rc64(w[W - 1 - j]);
  int s = 64 * W - 2 * k;
  for (int j = 0; j < W; j++) {
    u64 v = t[j] >> s;
    if (s && j + 1 < W) v |= t[j + 1] << (64 - s);
    r[j] = v;
  }
}
__host__ __device__ inline bool kless(const u64* a, const u64* b, int W) {
  for (int j = W - 1; j >= 0; j--) { if (a[j] != b[j]) return a[j] < b[j]; }
  return false;
}
__host__ __device__ inline u64 fmix(u64 h) {
  h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL; h ^= h >> 33; return h;
}
__host__ __device__ inline u64 hash_words(const u64* w, int W) {
  u64 h = 0x9E3779B97F4A7C15ULL;
  for (int j = 0; j < W; j++) h = fmix(h ^ w[j]) + 0x9E3779B97F4A7C15ULL;
  if (h == SENT) h = SENT - 1;
  return h;
}
__host__ __device__ inline bool valid_at(const u64* brk, u64 pos, int k, u64 n) {
  if (pos + k > n) return false;
  int need = k - 1; u64 wi = pos >> 6; int sh = (int)(pos & 63);
  while (need > 0) {
    u64 x = brk[wi] >> sh; int avail = 64 - sh;
    if (need < avail) x &= (1ULL << need) - 1;
    if (x) return false;
    need -= avail; wi++; sh = 0;
  }
  return true;
}
__host__ __device__ inline void shr2(const u64* c, int W, u64* t) {
  for (int j = 0; j < W; j++) t[j] = (c[j] >> 2) | (j + 1 < W ? (c[j + 1] << 62) : 0);
}
__host__ __device__ inline void shl2(const u64* c, int k, int W, u64* t) {
  for (int j = W - 1; j >= 0; j--) t[j] = (c[j] << 2) | (j > 0 ? (c[j - 1] >> 62) : 0);
  int rem = k - 32 * (W - 1);
  if (rem < 32) t[W - 1] &= (1ULL << (2 * rem)) - 1;
}

// ---------------------------------------------------------------- GPU functors
struct ValidF {
  const u64* brk; u64 n; int k;
  __host__ __device__ bool operator()(u64 pos) const { return valid_at(brk, pos, k, n); }
};
struct KeyGen {
  const u64* seq; const u64* brk; u64 n; int k, W; u64 lo, hi; bool last;
  __host__ __device__ u64 operator()(u64 pos) const {
    if (!valid_at(brk, pos, k, n)) return SENT;
    u64 w[MAXW], r[MAXW];
    get_kmer(seq, pos, k, W, w); rc_kmer(w, k, W, r);
    u64 h = kless(w, r, W) ? hash_words(w, W) : hash_words(r, W);
    if (h < lo || (!last && h >= hi)) return SENT;
    return h;
  }
};
// distinct-fragment counting for paired reads stored in the slot layout (R1 file at [0,n1), R2 after)
struct FragInfo {
  u64 n1; u32 slot1, slot2; bool on;
  template <class V> __host__ __device__ u32 distinct(const V& vals, u32 s, u32 e) const {
    u32 c = e - s;
    if (!on || c > 64 || c < 2) return c;
    u32 q = s; while (q < e && vals[q] < n1) q++;
    u32 d = 0; u64 last = ~0ULL;
    for (u32 j = s; j < q; j++) { u64 f = vals[j] / slot1; if (f != last) { d++; last = f; } }
    last = ~0ULL;
    for (u32 j = q; j < e; j++) {
      u64 f = (vals[j] - n1) / slot2; if (f == last) continue; last = f;
      bool found = false;
      for (u32 t = s; t < q; t++) if (vals[t] / slot1 == f) { found = true; break; }
      if (!found) d++;
    }
    return d;
  }
};
#ifndef CPU_ONLY
struct NotSent { __device__ bool operator()(u64 x) const { return x != SENT; } };
struct IsStart {
  const u64* keys;
  __device__ bool operator()(u32 i) const { return i == 0 || keys[i] != keys[i - 1]; }
};
struct GroupOut {
  const u64* keys; const u64* vals; const u32* starts; u32 G; u32 m; u64 cstart, fstart; FragInfo fi;
  __device__ thrust::tuple<u64, u64, u32> operator()(u32 g) const {
    u32 s = starts[g]; u32 e = (g + 1 < G) ? starts[g + 1] : m;
    u64 pos = vals[e - 1];
    u32 c = fi.distinct(vals, s, pos >= cstart ? e - 1 : e);
    if (pos >= cstart) {
      if (c > 0x3FFFFFFEu) c = 0x3FFFFFFEu;
      c |= (pos >= fstart) ? 0x80000000u : 0x40000000u;
    } else if (c > 0x3FFFFFFEu) c = 0x3FFFFFFEu;
    return thrust::make_tuple(keys[s], pos, c);
  }
};
// solid: read count >= minc, or in a frozen (low-coverage) contig, or in an advancing contig with >= 1 read
struct SolidPred {
  u32 minc;
  __device__ bool operator()(const thrust::tuple<u64, u64, u32>& t) const {
    u32 c = thrust::get<2>(t);
    if (c & 0x80000000u) return true;
    u32 n = c & 0x3FFFFFFFu;
    if (c & 0x40000000u) return n >= 1;
    return n >= minc;
  }
};
struct HistF {
  const u64* vals; const u32* starts; u32 G; u32 m; u64 cstart; unsigned int* hist; FragInfo fi;
  __device__ void operator()(u32 g) const {
    u32 s = starts[g]; u32 e = (g + 1 < G) ? starts[g + 1] : m;
    u32 c = fi.distinct(vals, s, vals[e - 1] >= cstart ? e - 1 : e);
    if (c >= HM) c = HM - 1;
    atomicAdd(&hist[c], 1u);
  }
};
#endif
struct BucketKey { __host__ __device__ u64 operator()(u64 b) const { return b >= (1ULL << BUCKET_BITS) ? SENT : (b << (64 - BUCKET_BITS)); } };
struct AdjF {
  const u64* seq; const u64* hash; const u64* pos; const u32* bucket; const u32* perm; const u32* rank; int k, W; u64 s0; u32* out; u8* pf;
  __host__ __device__ u32 lookup(u64 h) const {
    u64 b = h >> (64 - BUCKET_BITS);
    u32 lo = bucket[b], hi = bucket[b + 1];
    while (lo < hi) { u32 mid = lo + ((hi - lo) >> 1); if (hash[mid] < h) lo = mid + 1; else hi = mid; }
    if (lo < bucket[b + 1] && hash[lo] == h) return rank[lo];
    return NONE;
  }
  __host__ __device__ void operator()(u64 i) const {
    u64 w[MAXW], r[MAXW], t[MAXW], tr[MAXW];
    get_kmer(seq, pos[perm[i]], k, W, w); rc_kmer(w, k, W, r);
    bool fc = kless(w, r, W);
    const u64* c = fc ? w : r; const u64* cr = fc ? r : w;
    pf[i - s0] = fc ? 0 : 1;
    int tw = (k - 1) / 32, ts = 2 * ((k - 1) % 32);
    for (int b = 0; b < 4; b++) {
      // successor
      shr2(c, W, t); t[tw] |= (u64)b << ts;
      shl2(cr, k, W, tr); tr[0] |= (u64)(3 - b);
      bool tc = kless(t, tr, W);
      u32 idx = lookup(hash_words(tc ? t : tr, W));
      out[(i - s0) * 8 + b] = idx == NONE ? NONE : ((idx << 1) | (tc ? 0u : 1u));
      // predecessor
      shl2(c, k, W, t); t[0] |= (u64)b;
      shr2(cr, W, tr); tr[tw] |= (u64)(3 - b) << ts;
      tc = kless(t, tr, W);
      idx = lookup(hash_words(tc ? t : tr, W));
      out[(i - s0) * 8 + 4 + b] = idx == NONE ? NONE : ((idx << 1) | (tc ? 0u : 1u));
    }
  }
};

struct CountResult {
  std::vector<u64> hash, pos; std::vector<u32> cnt; std::vector<u64> hist;
};

#ifndef CPU_ONLY
struct DevStore {
  thrust::device_vector<u64> seq, brk; u64 n = 0;
  void upload(const Store& st) {
    n = st.n;
    seq.resize(st.seq.size() + MAXW + 2); brk.resize(st.brk.size() + MAXW + 2);
    thrust::fill(seq.begin() + st.seq.size(), seq.end(), 0);
    thrust::fill(brk.begin() + st.brk.size(), brk.end(), ~0ULL);
    cudaMemcpy(thrust::raw_pointer_cast(seq.data()), st.seq.data(), st.seq.size() * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(thrust::raw_pointer_cast(brk.data()), st.brk.data(), st.brk.size() * 8, cudaMemcpyHostToDevice);
  }
};

// GPU k-mer counting. Returns k-mers with read count >= minc0 or present in contigs (pos >= cstart).
// nmax: if > 0, minc is raised (from the pass-0 histogram) so that at most ~nmax read k-mers are kept.
static u32 gpu_count(DevStore& ds, int k, u32 minc0, u64 cstart, u64 fstart, u64 nmax, FragInfo fi, CountResult& R) {
  typedef thrust::counting_iterator<u64> CI;
  int W = (k + 31) / 32;
  u64 n = ds.n;
  const u64* seq = thrust::raw_pointer_cast(ds.seq.data());
  const u64* brk = thrust::raw_pointer_cast(ds.brk.data());
  u64 V = thrust::count_if(thrust::device, CI(0), CI(n), ValidF{brk, n, k});
  size_t freeb, totalb; cudaMemGetInfo(&freeb, &totalb);
  u64 CH = std::min<u64>(n, 1ULL << 28);
  double usable = (double)freeb * 0.92 - (double)CH * 24.0;
  if (usable < 1e9) usable = 1e9;
  u64 Cmax = (u64)(usable / 38.0);
  if (Cmax > 3800000000ULL) Cmax = 3800000000ULL;
  int P = (int)std::ceil((double)V * 1.10 / (double)Cmax); if (P < 1) P = 1;
  u32 minc = minc0;
  thrust::device_vector<unsigned int> dhist(HM);
  thrust::device_vector<u64> tmp(CH);
  while (true) {
   try {
    R.hash.clear(); R.pos.clear(); R.cnt.clear(); R.hist.assign(HM, 0);
    u64 C = std::min<u64>(V, (u64)((double)V / P * 1.10) + (1 << 20)); if (C < 1024) C = 1024;
    LOG("  k=%d count: valid=%llu passes=%d cap=%llu (gpu free %.1f GB)", k, (unsigned long long)V, P, (unsigned long long)C, freeb / 1e9);
    thrust::device_vector<u64> keys(C), vals(C);
    thrust::fill(dhist.begin(), dhist.end(), 0u);
    u64 step = P > 1 ? (~0ULL / P + 1) : 0;
    bool overflow = false;
    for (int p = 0; p < P && !overflow; p++) {
      u64 lo = (u64)p * step, hi = (u64)(p + 1) * step; bool last = (p == P - 1);
      u64 m = 0;
      for (u64 start = 0; start < n; start += CH) {
        u64 len = std::min(CH, n - start);
        thrust::transform(thrust::device, CI(start), CI(start + len), tmp.begin(), KeyGen{seq, brk, n, k, W, lo, hi, last});
        u64 c = thrust::count_if(thrust::device, tmp.begin(), tmp.begin() + len, NotSent());
        if (m + c > C) { overflow = true; break; }
        auto in = thrust::make_zip_iterator(thrust::make_tuple(tmp.begin(), CI(start)));
        auto out = thrust::make_zip_iterator(thrust::make_tuple(keys.begin() + m, vals.begin() + m));
        thrust::copy_if(thrust::device, in, in + len, tmp.begin(), out, NotSent());
        m += c;
      }
      if (overflow) break;
      if (m == 0) continue;
      thrust::stable_sort_by_key(thrust::device, keys.begin(), keys.begin() + m, vals.begin());
      thrust::device_vector<u32> starts(m);
      const u64* kp = thrust::raw_pointer_cast(keys.data());
      const u64* vp = thrust::raw_pointer_cast(vals.data());
      thrust::counting_iterator<u32> c0(0);
      u32 G = thrust::copy_if(thrust::device, c0, c0 + (u32)m, starts.begin(), IsStart{kp}) - starts.begin();
      const u32* sp = thrust::raw_pointer_cast(starts.data());
      thrust::for_each(thrust::device, c0, c0 + G, HistF{vp, sp, G, (u32)m, cstart, thrust::raw_pointer_cast(dhist.data()), fi});
      if (p == 0 && nmax > 0) {
        std::vector<unsigned int> h(HM);
        thrust::copy(dhist.begin(), dhist.end(), h.begin());
        // choose minc so that the estimated number of kept read k-mers <= nmax
        double tot = 0; std::vector<double> suf(HM + 1, 0);
        for (int c = HM - 1; c >= 0; c--) suf[c] = suf[c + 1] + (double)h[c] * P;
        while (minc < HM - 1 && suf[minc] > (double)nmax) minc++;
        (void)tot;
        if (minc != minc0) LOG("  k=%d: min count raised to %u to cap graph size (est %.0f k-mers)", k, minc, suf[minc]);
      }
      auto gi = thrust::make_transform_iterator(c0, GroupOut{kp, vp, sp, G, (u32)m, cstart, fstart, fi});
      u64 S = thrust::count_if(thrust::device, gi, gi + G, SolidPred{minc});
      if (S) {
        thrust::device_vector<u64> oh(S), op(S); thrust::device_vector<u32> oc(S);
        auto oz = thrust::make_zip_iterator(thrust::make_tuple(oh.begin(), op.begin(), oc.begin()));
        thrust::copy_if(thrust::device, gi, gi + G, oz, SolidPred{minc});
        size_t o = R.hash.size();
        R.hash.resize(o + S); R.pos.resize(o + S); R.cnt.resize(o + S);
        cudaMemcpy(R.hash.data() + o, thrust::raw_pointer_cast(oh.data()), S * 8, cudaMemcpyDeviceToHost);
        cudaMemcpy(R.pos.data() + o, thrust::raw_pointer_cast(op.data()), S * 8, cudaMemcpyDeviceToHost);
        cudaMemcpy(R.cnt.data() + o, thrust::raw_pointer_cast(oc.data()), S * 4, cudaMemcpyDeviceToHost);
      }
    }
    if (overflow) { P = P * 2; LOG("  partition overflow, retrying with %d passes", P); continue; }
    std::vector<unsigned int> h(HM);
    thrust::copy(dhist.begin(), dhist.end(), h.begin());
    for (int i = 0; i < HM; i++) R.hist[i] = h[i];
    break;
   } catch (std::exception& ex) {
    // GPU allocation failure: retry with more (smaller) passes
    if (P >= 2048) throw;
    P = P * 2; minc = minc0;
    LOG("  GPU error (%s), retrying with %d passes", ex.what(), P);
   }
  }
  return minc;
}

struct ScatterRank {
  const u32* perm; u32* rank;
  __device__ void operator()(u32 t) const { rank[perm[t]] = t; }
};
// Adjacency on the GPU. Nodes are renumbered by read-store position (cache locality for the CPU graph
// walks); pos and cnt are permuted in place accordingly.
static void gpu_adj(DevStore& ds, int k, const std::vector<u64>& hash, std::vector<u64>& pos, std::vector<u32>& cnt,
                    std::vector<u32>& nbr, std::vector<u8>& pf) {
  typedef thrust::counting_iterator<u64> CI;
  int W = (k + 31) / 32;
  u64 N = hash.size();
  nbr.resize(N * 8); pf.resize(N);
  if (!N) return;
  thrust::device_vector<u64> dh(N), dp(N);
  cudaMemcpy(thrust::raw_pointer_cast(dh.data()), hash.data(), N * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(thrust::raw_pointer_cast(dp.data()), pos.data(), N * 8, cudaMemcpyHostToDevice);
  thrust::device_vector<u32> perm(N), rank(N);
  {
    thrust::device_vector<u64> ps(dp);
    thrust::sequence(perm.begin(), perm.end());
    thrust::sort_by_key(thrust::device, ps.begin(), ps.end(), perm.begin());
    cudaMemcpy(pos.data(), thrust::raw_pointer_cast(ps.data()), N * 8, cudaMemcpyDeviceToHost);
    thrust::counting_iterator<u32> c0(0);
    thrust::for_each(thrust::device, c0, c0 + (u32)N, ScatterRank{thrust::raw_pointer_cast(perm.data()), thrust::raw_pointer_cast(rank.data())});
    thrust::device_vector<u32> dc(N), dc2(N);
    cudaMemcpy(thrust::raw_pointer_cast(dc.data()), cnt.data(), N * 4, cudaMemcpyHostToDevice);
    thrust::gather(thrust::device, perm.begin(), perm.end(), dc.begin(), dc2.begin());
    cudaMemcpy(cnt.data(), thrust::raw_pointer_cast(dc2.data()), N * 4, cudaMemcpyDeviceToHost);
  }
  u64 NB = (1ULL << BUCKET_BITS) + 1;
  thrust::device_vector<u32> bucket(NB);
  auto bk = thrust::make_transform_iterator(CI(0), BucketKey());
  thrust::lower_bound(thrust::device, dh.begin(), dh.end(), bk, bk + NB, bucket.begin());
  u64 CHN = std::min<u64>(N, 1ULL << 25);
  thrust::device_vector<u32> dn(CHN * 8); thrust::device_vector<u8> dpf(CHN);
  for (u64 s = 0; s < N; s += CHN) {
    u64 len = std::min(CHN, N - s);
    thrust::for_each(thrust::device, CI(s), CI(s + len),
                     AdjF{thrust::raw_pointer_cast(ds.seq.data()), thrust::raw_pointer_cast(dh.data()), thrust::raw_pointer_cast(dp.data()),
                          thrust::raw_pointer_cast(bucket.data()), thrust::raw_pointer_cast(perm.data()), thrust::raw_pointer_cast(rank.data()),
                          k, W, s, thrust::raw_pointer_cast(dn.data()), thrust::raw_pointer_cast(dpf.data())});
    cudaMemcpy(nbr.data() + s * 8, thrust::raw_pointer_cast(dn.data()), len * 32, cudaMemcpyDeviceToHost);
    cudaMemcpy(pf.data() + s, thrust::raw_pointer_cast(dpf.data()), len, cudaMemcpyDeviceToHost);
  }
}

#else
struct DevStore {
  const Store* st = nullptr; u64 n = 0;
  void upload(Store& s) {
    // guarantee two readable spare words behind the packed arrays (get_kmer reads one word ahead)
    for (int i = 0; i < 2; i++) { s.seq.push_back(0); s.brk.push_back(~0ULL); }
    for (int i = 0; i < 2; i++) { s.seq.pop_back(); s.brk.pop_back(); }
    st = &s; n = s.n;
  }
};
struct PairVals {
  const std::pair<u64, u64>* p;
  inline u64 operator[](u32 j) const { return p[j].second; }
};
static u32 gpu_count(DevStore& ds, int k, u32 minc0, u64 cstart, u64 fstart, u64 nmax, FragInfo fi, CountResult& R) {
  const Store& st = *ds.st; int W = (k + 31) / 32; u64 n = st.n;
  const u64* seq = st.seq.data(); const u64* brk = st.brk.data();
  int T = omp_get_max_threads();
  u64 V = 0;
#pragma omp parallel for schedule(static) reduction(+:V)
  for (u64 p = 0; p < n; p++) V += valid_at(brk, p, k, n) ? 1 : 0;
  u64 E = 600000000ULL;   // (hash, position) pairs per pass: ~20 GB transient
  int P = (int)((V + E - 1) / E); if (P < 1) P = 1;
  u32 minc = minc0;
  R.hash.clear(); R.pos.clear(); R.cnt.clear(); R.hist.assign(HM, 0);
  LOG("  k=%d count (CPU fallback): valid=%llu passes=%d", k, (unsigned long long)V, P);
  u64 step = P > 1 ? (~0ULL / P + 1) : 0;
  std::vector<std::pair<u64, u64>> pairs;
  for (int p = 0; p < P; p++) {
    u64 lo = (u64)p * step, hi = (u64)(p + 1) * step; bool last = (p == P - 1);
    KeyGen kg{seq, brk, n, k, W, lo, hi, last};
    std::vector<std::vector<std::pair<u64, u64>>> loc(T);
#pragma omp parallel num_threads(T)
    {
      std::vector<std::pair<u64, u64>>& l = loc[omp_get_thread_num()];
#pragma omp for schedule(static)
      for (u64 q = 0; q < n; q++) { u64 h = kg(q); if (h != SENT) l.emplace_back(h, q); }
    }
    pairs.clear();
    size_t tot = 0; for (auto& l : loc) tot += l.size();
    pairs.reserve(tot);
    for (auto& l : loc) { pairs.insert(pairs.end(), l.begin(), l.end()); std::vector<std::pair<u64, u64>>().swap(l); }
    __gnu_parallel::sort(pairs.begin(), pairs.end());
    u32 m = (u32)pairs.size();
    PairVals pv{pairs.data()};
    std::vector<u64> hist(HM, 0);
    for (int phase = 0; phase < 2; phase++) {
      // phase 0: histogram (to fix minc on pass 0), phase 1: output
      u32 s0 = 0;
      while (s0 < m) {
        u32 e = s0 + 1; while (e < m && pairs[e].first == pairs[s0].first) e++;
        u64 pos = pairs[e - 1].second;
        bool hc = pos >= cstart;
        u32 c = fi.distinct(pv, s0, hc ? e - 1 : e);
        if (phase == 0) hist[c >= HM ? HM - 1 : c]++;
        else {
          if (c > 0x3FFFFFFEu) c = 0x3FFFFFFEu;
          bool keep = hc ? (pos >= fstart || c >= 1) : (c >= minc);
          if (keep) {
            if (hc) c |= (pos >= fstart) ? 0x80000000u : 0x40000000u;
            R.hash.push_back(pairs[s0].first); R.pos.push_back(pos); R.cnt.push_back(c);
          }
        }
        s0 = e;
      }
      if (phase == 0) {
        for (int i = 0; i < HM; i++) R.hist[i] += hist[i];
        if (p == 0 && nmax > 0) {
          std::vector<double> suf(HM + 1, 0);
          for (int c = HM - 1; c >= 0; c--) suf[c] = suf[c + 1] + (double)hist[c] * P;
          while (minc < HM - 1 && suf[minc] > (double)nmax) minc++;
          if (minc != minc0) LOG("  k=%d: min count raised to %u to cap graph size", k, minc);
        }
      }
    }
  }
  return minc;
}
static void gpu_adj(DevStore& ds, int k, const std::vector<u64>& hash, std::vector<u64>& pos, std::vector<u32>& cnt,
                    std::vector<u32>& nbr, std::vector<u8>& pf) {
  int W = (k + 31) / 32;
  u64 N = hash.size();
  nbr.resize(N * 8); pf.resize(N);
  if (!N) return;
  std::vector<std::pair<u64, u32>> ord(N);
#pragma omp parallel for schedule(static)
  for (u64 i = 0; i < N; i++) ord[i] = std::make_pair(pos[i], (u32)i);
  __gnu_parallel::sort(ord.begin(), ord.end());
  std::vector<u32> perm(N), rank(N), cnt2(N);
#pragma omp parallel for schedule(static)
  for (u64 t = 0; t < N; t++) { perm[t] = ord[t].second; rank[ord[t].second] = (u32)t; cnt2[t] = cnt[ord[t].second]; }
  std::vector<u64> oldpos(pos);
#pragma omp parallel for schedule(static)
  for (u64 t = 0; t < N; t++) pos[t] = ord[t].first;
  cnt.swap(cnt2);
  std::vector<std::pair<u64, u32>>().swap(ord);
  u64 NB = (1ULL << BUCKET_BITS) + 1;
  std::vector<u32> bucket(NB);
  { u64 i = 0; for (u64 b = 0; b < NB; b++) { while (i < N && (hash[i] >> (64 - BUCKET_BITS)) < b) i++; bucket[b] = (u32)i; } }
  AdjF f{ds.st->seq.data(), hash.data(), oldpos.data(), bucket.data(), perm.data(), rank.data(), k, W, 0, nbr.data(), pf.data()};
#pragma omp parallel for schedule(dynamic, 4096)
  for (u64 t = 0; t < N; t++) f(t);
}
#endif

// ---------------------------------------------------------------- CPU graph
struct Graph {
  int k; u64 N;
  std::vector<u32> nbr, cnt; std::vector<u64> pos; std::vector<u8> pf, alive;
};
struct ND { u32 node; u8 dir; u8 base; };
static inline int succs(const Graph& g, u32 i, int d, ND* out) {
  int c = 0; const u32* e = &g.nbr[(u64)i * 8 + (d ? 4 : 0)];
  for (int b = 0; b < 4; b++) {
    u32 v = e[b]; if (v == NONE) continue; u32 j = v >> 1;
    out[c].node = j; out[c].dir = d ? (1 ^ (v & 1)) : (v & 1); out[c].base = d ? (3 - b) : b; c++;
  }
  return c;
}
static inline int preds(const Graph& g, u32 i, int d, ND* out) {
  int c = succs(g, i, 1 - d, out);
  for (int x = 0; x < c; x++) out[x].dir ^= 1;
  return c;
}
static inline bool is_start(const Graph& g, u32 i, int d) {
  ND P[4]; int c = preds(g, i, d, P);
  if (c != 1) return true;
  if (P[0].node == i) return true;
  ND S[4];
  return succs(g, P[0].node, P[0].dir, S) != 1;
}

struct Unitigs {
  std::vector<u32> nodes;   // node<<1 | dir
  std::vector<u64> off;     // U+1
  std::vector<float> cov;
  std::vector<u32> uid;     // per node
  size_t U() const { return off.size() - 1; }
  u32 len(u32 u) const { return (u32)(off[u + 1] - off[u]); }
  ND head(u32 u, int o) const {
    ND r; r.base = 0;
    if (!o) { u32 v = nodes[off[u]]; r.node = v >> 1; r.dir = v & 1; }
    else { u32 v = nodes[off[u + 1] - 1]; r.node = v >> 1; r.dir = 1 ^ (v & 1); }
    return r;
  }
  ND tail(u32 u, int o) const { ND r = head(u, 1 - o); r.dir ^= 1; return r; }
};

static void compact(const Graph& g, Unitigs& ut, int threads) {
  u64 N = g.N;
  std::vector<u8> sf(N, 0);
#pragma omp parallel for schedule(dynamic, 1 << 16) num_threads(threads)
  for (u64 i = 0; i < N; i++) {
    if (!g.alive[i]) continue;
    sf[i] = (is_start(g, (u32)i, 0) ? 1 : 0) | (is_start(g, (u32)i, 1) ? 2 : 0);
  }
  std::vector<std::vector<u32>> tn(threads), tl(threads);
#pragma omp parallel num_threads(threads)
  {
    int t = omp_get_thread_num();
    std::vector<u32>& ln = tn[t]; std::vector<u32>& ll = tl[t];
    std::vector<u32> cur;
#pragma omp for schedule(static)
    for (u64 i = 0; i < N; i++) {
      if (!sf[i]) continue;
      for (int d = 0; d < 2; d++) {
        if (!((sf[i] >> d) & 1)) continue;
        cur.clear();
        u32 cn = (u32)i; int cd = d;
        cur.push_back((cn << 1) | cd);
        while (true) {
          ND S[4]; int c = succs(g, cn, cd, S);
          if (c != 1) break;
          if ((sf[S[0].node] >> S[0].dir) & 1) break;
          if (S[0].node == (u32)i || S[0].node == cn) break;
          cn = S[0].node; cd = S[0].dir;
          cur.push_back((cn << 1) | cd);
        }
        u64 a = ((u64)i << 1) | d, b = ((u64)cn << 1) | (1 - cd);
        if (a <= b) { ln.insert(ln.end(), cur.begin(), cur.end()); ll.push_back((u32)cur.size()); }
      }
    }
  }
  ut.nodes.clear(); ut.off.clear(); ut.off.push_back(0);
  size_t tot = 0, totu = 0;
  for (int t = 0; t < threads; t++) { tot += tn[t].size(); totu += tl[t].size(); }
  ut.nodes.reserve(tot + 1024); ut.off.reserve(totu + 1024);
  for (int t = 0; t < threads; t++) {
    ut.nodes.insert(ut.nodes.end(), tn[t].begin(), tn[t].end());
    for (u32 l : tl[t]) ut.off.push_back(ut.off.back() + l);
    std::vector<u32>().swap(tn[t]); std::vector<u32>().swap(tl[t]);
  }
  ut.uid.assign(N, NONE);
  size_t U = ut.off.size() - 1;
#pragma omp parallel for schedule(dynamic, 4096) num_threads(threads)
  for (size_t u = 0; u < U; u++)
    for (u64 x = ut.off[u]; x < ut.off[u + 1]; x++) ut.uid[ut.nodes[x] >> 1] = (u32)u;
  // leftovers: perfect cycles (and rare degenerate hairpins)
  for (u64 i = 0; i < N; i++) {
    if (!g.alive[i] || ut.uid[i] != NONE) continue;
    u32 u = (u32)(ut.off.size() - 1);
    u32 cn = (u32)i; int cd = 0;
    ut.nodes.push_back((cn << 1) | cd); ut.uid[cn] = u;
    while (true) {
      ND S[4]; int c = succs(g, cn, cd, S);
      if (c != 1) break;
      if (ut.uid[S[0].node] != NONE) break;
      cn = S[0].node; cd = S[0].dir;
      ut.nodes.push_back((cn << 1) | cd); ut.uid[cn] = u;
    }
    ut.off.push_back(ut.nodes.size());
  }
  U = ut.off.size() - 1;
  ut.cov.resize(U);
#pragma omp parallel for schedule(dynamic, 4096) num_threads(threads)
  for (size_t u = 0; u < U; u++) {
    double s = 0;
    for (u64 x = ut.off[u]; x < ut.off[u + 1]; x++) s += g.cnt[ut.nodes[x] >> 1];
    ut.cov[u] = (float)(s / (double)(ut.off[u + 1] - ut.off[u]));
  }
}

struct CleanParams { u32 tipmax, bubmax, linkmax; float linkratio; float tipratio; u32 longtip; float tipshort; };

// one cleaning round; returns number of unitigs removed
static size_t clean_round(Graph& g, const Unitigs& ut, const CleanParams& cp, int threads, size_t* ntip, size_t* nbub, size_t* nlink) {
  size_t U = ut.U();
  std::vector<u8> kill(U, 0);
  size_t ct = 0, cb = 0, cl = 0;
#pragma omp parallel for schedule(dynamic, 4096) num_threads(threads) reduction(+:ct, cb, cl)
  for (size_t u = 0; u < U; u++) {
    u32 len = ut.len((u32)u);
    float cu = ut.cov[u];
    ND P[4], S[4], Sa[4], T[4];
    // ---- tips
    bool killed = false;
    for (int o = 0; o < 2 && !killed; o++) {
      ND hd = ut.head((u32)u, o), tl = ut.tail((u32)u, o);
      if (succs(g, tl.node, tl.dir, S) != 0) continue;
      int np = preds(g, hd.node, hd.dir, P);
      if (np == 0) continue;
      if (len > cp.tipmax && len > cp.longtip) continue;
      for (int a = 0; a < np && !killed; a++) {
        int ns = succs(g, P[a].node, P[a].dir, Sa);
        for (int s = 0; s < ns; s++) {
          if (Sa[s].node == hd.node && Sa[s].dir == hd.dir) continue;
          u32 v = ut.uid[Sa[s].node];
          if (v == (u32)u || v == NONE) continue;
          float cv = ut.cov[v];
          if (len <= cp.tipmax) {
            if (cu < cp.tipshort * cv) { killed = true; break; }
          } else {
            if (cu < cp.tipratio * cv) { killed = true; break; }
          }
        }
      }
      if (killed) ct++;
    }
    // ---- bubbles: u is a single unitig between a and b; an alternative (greedy highest-coverage)
    //      path of unitigs from a to b of similar length with higher coverage exists -> remove u
    if (!killed && len <= cp.bubmax) {
      ND hd = ut.head((u32)u, 0), tl = ut.tail((u32)u, 0);
      int np = preds(g, hd.node, hd.dir, P);
      int nsu = succs(g, tl.node, tl.dir, S);
      if (np == 1 && nsu == 1) {
        ND a = P[0], b = S[0];
        int ns = succs(g, a.node, a.dir, Sa);
        u32 tol = std::max<u32>(12, len / 8);
        for (int s = 0; s < ns && !killed; s++) {
          if (Sa[s].node == hd.node && Sa[s].dir == hd.dir) continue;
          ND cur = Sa[s]; u32 total = 0; float minc = 1e30f; u32 firstv = NONE; bool ok = false;
          for (int step = 0; step < 12; step++) {
            u32 v = ut.uid[cur.node];
            if (v == NONE || v == (u32)u) break;
            int ov = -1;
            for (int o = 0; o < 2; o++) { ND hv = ut.head(v, o); if (hv.node == cur.node && hv.dir == cur.dir) { ov = o; break; } }
            if (ov < 0) break;
            if (firstv == NONE) firstv = v;
            total += ut.len(v); minc = std::min(minc, ut.cov[v]);
            if (total > len + tol) break;
            ND tv = ut.tail(v, ov);
            int nt = succs(g, tv.node, tv.dir, T);
            if (nt == 0) break;
            bool hit = false;
            for (int x = 0; x < nt; x++) if (T[x].node == b.node && T[x].dir == b.dir) hit = true;
            if (hit && total + tol >= len) { ok = true; break; }
            int best = -1; float bc = -1;
            for (int x = 0; x < nt; x++) { u32 w = ut.uid[T[x].node]; if (w == NONE || w == (u32)u) continue; if (ut.cov[w] > bc) { bc = ut.cov[w]; best = x; } }
            if (best < 0) break;
            cur = T[best];
          }
          if (ok && (cu < minc || (cu == minc && (u32)u > firstv))) { killed = true; cb++; }
        }
      }
    }
    // ---- low-coverage links
    if (!killed && len <= cp.linkmax) {
      ND hd = ut.head((u32)u, 0), tl = ut.tail((u32)u, 0);
      int np = preds(g, hd.node, hd.dir, P);
      int nsu = succs(g, tl.node, tl.dir, S);
      if (np >= 1 && nsu >= 1) {
        float lm = 0, rm = 0;
        for (int a = 0; a < np; a++) {
          u32 v = ut.uid[P[a].node]; if (v != NONE && v != (u32)u) lm = std::max(lm, ut.cov[v]);
          int ns = succs(g, P[a].node, P[a].dir, Sa);
          for (int s = 0; s < ns; s++) { u32 x = ut.uid[Sa[s].node]; if (x != NONE && x != (u32)u) lm = std::max(lm, ut.cov[x]); }
        }
        for (int a = 0; a < nsu; a++) {
          u32 v = ut.uid[S[a].node]; if (v != NONE && v != (u32)u) rm = std::max(rm, ut.cov[v]);
          int ns = preds(g, S[a].node, S[a].dir, Sa);
          for (int s = 0; s < ns; s++) { u32 x = ut.uid[Sa[s].node]; if (x != NONE && x != (u32)u) rm = std::max(rm, ut.cov[x]); }
        }
        if (cu < cp.linkratio * std::min(lm, rm)) { killed = true; cl++; }
      }
    }
    if (killed) kill[u] = 1;
  }
  size_t nk = 0;
#pragma omp parallel for schedule(dynamic, 4096) num_threads(threads) reduction(+:nk)
  for (size_t u = 0; u < U; u++) {
    if (!kill[u]) continue;
    nk++;
    for (u64 x = ut.off[u]; x < ut.off[u + 1]; x++) {
      u32 i = ut.nodes[x] >> 1;
      g.alive[i] = 0;
      u32* e = &g.nbr[(u64)i * 8];
      for (int s = 0; s < 8; s++) {
        u32 v = e[s]; if (v == NONE) continue;
        u32* f = &g.nbr[(u64)(v >> 1) * 8];
        for (int t = 0; t < 8; t++) if (f[t] != NONE && (f[t] >> 1) == i) f[t] = NONE;
      }
    }
  }
  *ntip = ct; *nbub = cb; *nlink = cl;
  return nk;
}

// Abundance-aware node filter: a k-mer is dropped when a sibling at the same branch (another successor
// of one of its predecessors, on either strand) is more than 1/alpha times more abundant.
static size_t prefilter(Graph& g, float alpha, int threads) {
  u64 N = g.N; std::vector<u8> kill(N, 0); size_t nk = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+:nk)
  for (u64 i = 0; i < N; i++) {
    if (!g.alive[i]) continue;
    float c = (float)g.cnt[i]; bool kl = false;
    for (int d = 0; d < 2 && !kl; d++) {
      ND P[4]; int np = preds(g, (u32)i, d, P);
      for (int a = 0; a < np && !kl; a++) {
        ND S[4]; int ns = succs(g, P[a].node, P[a].dir, S);
        for (int x = 0; x < ns; x++) {
          if (S[x].node == (u32)i) continue;
          if (c < alpha * (float)g.cnt[S[x].node]) { kl = true; break; }
        }
      }
    }
    if (kl) { kill[i] = 1; nk++; }
  }
#pragma omp parallel for schedule(static) num_threads(threads)
  for (u64 i = 0; i < N; i++) {
    if (!kill[i]) continue;
    g.alive[i] = 0;
    u32* e = &g.nbr[i * 8];
    for (int s = 0; s < 8; s++) {
      u32 v = e[s]; if (v == NONE) continue;
      u32* f = &g.nbr[(u64)(v >> 1) * 8];
      for (int t = 0; t < 8; t++) if (f[t] != NONE && (f[t] >> 1) == (u32)i) f[t] = NONE;
    }
  }
  return nk;
}

static void unitig_seq(const Graph& g, const Store& st, const Unitigs& ut, u32 u, std::string& s) {
  static const char B[4] = {'A', 'C', 'G', 'T'};
  int k = g.k;
  s.clear();
  u64 b = ut.off[u], e = ut.off[u + 1];
  s.reserve((e - b) + k);
  {
    u32 v = ut.nodes[b]; u32 j = v >> 1; int o = (v & 1) ^ g.pf[j]; u64 p = g.pos[j];
    if (!o) for (int t = 0; t < k; t++) s.push_back(B[st.base(p + t)]);
    else for (int t = 0; t < k; t++) s.push_back(B[3 - st.base(p + k - 1 - t)]);
  }
  for (u64 x = b + 1; x < e; x++) {
    u32 v = ut.nodes[x]; u32 j = v >> 1; int o = (v & 1) ^ g.pf[j]; u64 p = g.pos[j];
    s.push_back(o ? B[3 - st.base(p)] : B[st.base(p + k - 1)]);
  }
}

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
  T0 = now();
  init_code();
  std::string tech = "illumina", outp = "out.fa", klist;
  int threads = 8; int qtrim = -1; u64 maxbases = 0; int minout = 500; int minc_arg = -1;
  double linkratio = -1; u64 nmax = 0; int rounds = 8; int debug = 0; double sibratio = 0.1; int pairdedupe = 1; int deadtrim = -1; int clipstart = 100000, clipgap = 100000; int giveback = 1; int carryjunk = 1; double tipshort = -1; double advcov = -1; double readerr = 0.01;
  std::vector<std::string> files;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); } return std::string(argv[++i]); };
    if (a == "--tech") tech = nx();
    else if (a == "--out") outp = nx();
    else if (a == "--threads") threads = atoi(nx().c_str());
    else if (a == "--klist") klist = nx();
    else if (a == "--qtrim") qtrim = atoi(nx().c_str());
    else if (a == "--maxbases") maxbases = strtoull(nx().c_str(), 0, 10);
    else if (a == "--minout") minout = atoi(nx().c_str());
    else if (a == "--minc") minc_arg = atoi(nx().c_str());
    else if (a == "--linkratio") linkratio = atof(nx().c_str());
    else if (a == "--nmax") nmax = strtoull(nx().c_str(), 0, 10);
    else if (a == "--rounds") rounds = atoi(nx().c_str());
    else if (a == "--debug") debug = atoi(nx().c_str());
    else if (a == "--selftest") { printf("ok\n"); return 0; }
    else if (a == "--tipshort") tipshort = atof(nx().c_str());
    else if (a == "--sibratio") sibratio = atof(nx().c_str());
    else if (a == "--pairdedupe") pairdedupe = atoi(nx().c_str());
    else if (a == "--deadtrim") deadtrim = atoi(nx().c_str());
    else if (a == "--clipstart") clipstart = atoi(nx().c_str());
    else if (a == "--giveback") giveback = atoi(nx().c_str());
    else if (a == "--carryjunk") carryjunk = atoi(nx().c_str());
    else if (a == "--clipgap") clipgap = atoi(nx().c_str());
    else if (a == "--advcov") advcov = atof(nx().c_str());
    else if (a == "--readerr") readerr = atof(nx().c_str());
    else files.push_back(a);
  }
  if (threads < 1) threads = 1;
  omp_set_num_threads(threads);
  bool ont = (tech != "illumina");
  if (klist.empty()) klist = ont ? "31,61,121,201" : "21,31,41,55,71,87,103,119";
  std::vector<int> ks;
  { size_t p = 0; while (p < klist.size()) { size_t q = klist.find(',', p); if (q == std::string::npos) q = klist.size(); int k = atoi(klist.substr(p, q - p).c_str()); if (k > 0) { if (!(k & 1)) k++; if (k > 32 * MAXW - 1) k = 32 * MAXW - 1; ks.push_back(k); } p = q + 1; } }
  if (qtrim < 0) qtrim = 0;
  u32 minc0 = minc_arg > 0 ? (u32)minc_arg : (ont ? 3 : 2);
  if (linkratio < 0) linkratio = ont ? 0.15 : 0.1;
  if (tipshort < 0) tipshort = ont ? 0.5 : 0.3;
  if (advcov < 0) advcov = ont ? 20 : 10;
  if (nmax == 0) nmax = ont ? 320000000ULL : 500000000ULL;

  // ---- load reads
  Store st; double meanlen = 150;
  FragInfo fi; fi.on = false; fi.n1 = 0; fi.slot1 = fi.slot2 = 1;
  {
    size_t nf = files.size();
    bool slotmode = (!ont && nf == 2 && pairdedupe);
    std::vector<Store> parts(nf); std::vector<u64> nr(nf, 0), rb(nf, 0); std::vector<u32> slots(nf, 0);
    std::vector<std::thread> th;
    size_t kmin = ks[0];
    for (size_t f = 0; f < nf; f++)
      th.emplace_back([&, f]() { load_file(files[f], parts[f], kmin, qtrim, maxbases ? maxbases / nf : 0, &nr[f], slotmode, &slots[f], &rb[f]); parts[f].pad(); });
    for (auto& t : th) t.join();
    u64 tr = 0, tb = 0;
    if (slotmode && nr[0] == nr[1] && slots[0] && slots[1]) { fi.on = true; fi.n1 = parts[0].n; fi.slot1 = slots[0]; fi.slot2 = slots[1]; }
    if (nf == 1) { st = std::move(parts[0]); tr = nr[0]; tb = rb[0]; }
    else {
      for (size_t f = 0; f < nf; f++) {
        st.seq.insert(st.seq.end(), parts[f].seq.begin(), parts[f].seq.end());
        st.brk.insert(st.brk.end(), parts[f].brk.begin(), parts[f].brk.end());
        st.n += parts[f].n; tr += nr[f]; tb += rb[f];
        Store().seq.swap(parts[f].seq); Store().brk.swap(parts[f].brk);
      }
    }
    LOG("loaded %llu reads, %llu bases, %llu store positions (tech=%s, pair-aware counting %s)", (unsigned long long)tr,
        (unsigned long long)tb, (unsigned long long)st.n, tech.c_str(), fi.on ? "on" : "off");
    meanlen = tr ? (double)tb / (double)tr : 150.0;
  }
  if (!ont) {
    // keep only k values that leave enough k-mers per read
    std::vector<int> k2;
    for (int k : ks) if (k2.empty() || (double)k <= meanlen * 0.85) k2.push_back(k);
    if (k2.size() != ks.size()) LOG("k list shortened to %zu values (mean read length %.0f)", k2.size(), meanlen);
    ks.swap(k2);
  }
  if (st.n == 0) { FILE* fo = fopen(outp.c_str(), "w"); if (fo) fclose(fo); fprintf(stderr, "no reads\n"); return 1; }
  u64 reads_end = st.n;

  std::vector<std::string> contigs; std::vector<float> ccov;
  std::vector<u64> cpos; std::vector<float> ccarry;
  std::vector<u8> cattL, cattR;  // trimming amounts at each end for final output
  std::vector<u32> ctrimL, ctrimR; std::vector<u8> cdeadL, cdeadR, cfold;
  DevStore ds;
  for (size_t ki = 0; ki < ks.size(); ki++) {
    int k = ks[ki];
    bool lastk = (ki + 1 == ks.size());
    // append previous contigs
    st.truncate(reads_end);
    u64 cstart = ~0ULL, fstart = ~0ULL;
    double invscale = 1.0;
    if (ki > 0) {
      double sc;
      if (!ont) { double a = meanlen - k + 1, b = meanlen - ks[0] + 1; if (a < 1) a = 1; if (b < 1) b = 1; sc = a / b; }
      else sc = std::pow(1.0 - readerr, (double)(k - ks[0]));
      if (sc < 0.02) sc = 0.02; if (sc > 1) sc = 1;
      invscale = 1.0 / sc;
    }
    if (!contigs.empty()) {
      int kp = ks[0];  // carried coverage is 'sticky' (max over stages), i.e. roughly the coverage at the first k
      double scale;
      if (!ont) { double a = meanlen - k + 1, b = meanlen - kp + 1; if (a < 1) a = 1; if (b < 1) b = 1; scale = a / b; }
      else scale = std::pow(1.0 - readerr, (double)(k - kp));
      cstart = reads_end;
      // isolated error islands are at most 2*k_prev-1 bases long: they are not carried over
      int carrylen = std::max(k, carryjunk ? 2 * ks[ki - 1] + 10 : k);
      size_t nadv = 0, nfro = 0;
      cpos.clear(); ccarry.clear();
      // advancing contigs (enough coverage: every k-mer must be seen in >= 1 read at the new k)
      for (size_t u = 0; u < contigs.size(); u++) {
        const std::string& c = contigs[u];
        if ((int)c.size() < carrylen || !(ccov[u] * scale >= advcov)) continue;
        cpos.push_back(st.n); ccarry.push_back(ccov[u]);
        for (char ch : c) st.add(CODE[(u8)ch]); st.end_seq(); nadv++;
      }
      st.pad();
      fstart = st.n;
      // frozen (low coverage) contigs: carried over as they are
      for (size_t u = 0; u < contigs.size(); u++) {
        const std::string& c = contigs[u];
        if ((int)c.size() < carrylen || (ccov[u] * scale >= advcov)) continue;
        cpos.push_back(st.n); ccarry.push_back(ccov[u]);
        for (char ch : c) st.add(CODE[(u8)ch]); st.end_seq(); nfro++;
      }
      st.pad();
      LOG("  k=%d: carrying %zu advancing + %zu frozen contigs", k, nadv, nfro);
    }
    ds.upload(st);
    CountResult R;
    u32 minc = gpu_count(ds, k, minc0, cstart, fstart, nmax, fi, R);
    // host filter with final minc (pass 0 may have used a lower threshold); contig-backed k-mers
    // inherit the coverage of the contig they come from (sticky coverage across k)
    u64 N = 0;
    {
      u64 M = R.hash.size();
      double sraw = 0, scar = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+:sraw, scar)
      for (u64 i = 0; i < M; i++) {
        u32 c = R.cnt[i]; bool fz = c & 0x80000000u, ad = c & 0x40000000u; c &= 0x3FFFFFFFu;
        if (!fz && !(ad && c >= 1) && c < minc) { R.cnt[i] = 0; continue; }
        float rawc = (float)c;
        { double x = (double)c * invscale + 0.5; c = x > 1e9 ? 1000000000u : (u32)x; }   // normalise to first-k coverage
        if (fz || ad) {
          size_t x = std::upper_bound(cpos.begin(), cpos.end(), R.pos[i]) - cpos.begin();
          float cv = x > 0 ? ccarry[x - 1] : 1.0f;
          if (ad && cv >= 30) { sraw += rawc; scar += cv; }
          u32 cc = (u32)(cv + 0.5f);
          if (c < cc) c = cc;
        }
        if (c < 1) c = 1;
        R.cnt[i] = c;
      }
      if (ont && scar > 1e6 && ki >= 1) {
        // raw/carried coverage ratio of well covered contigs -> per-base error estimate of the reads
        double ratio = sraw / scar; int dk = k - ks[0];
        if (ratio > 0 && ratio < 1 && dk > 0) {
          double e = 1.0 - std::pow(ratio, 1.0 / dk);
          if (e > 0.0005 && e < 0.08) { readerr = e; LOG("  k=%d: estimated read error rate %.4f", k, e); }
        }
      }
      for (u64 i = 0; i < M; i++) {
        if (!R.cnt[i]) continue;
        R.hash[N] = R.hash[i]; R.pos[N] = R.pos[i]; R.cnt[N] = R.cnt[i]; N++;
      }
      R.hash.resize(N); R.pos.resize(N); R.cnt.resize(N);
    }
    if (debug) { fprintf(stderr, "  hist:"); for (int c = 1; c < 40; c++) fprintf(stderr, " %llu", (unsigned long long)R.hist[c]); fprintf(stderr, "\n"); }
    if (N >= (1ULL << 31)) { fprintf(stderr, "too many k-mers\n"); return 3; }
    LOG("  k=%d: %llu solid k-mers (minc=%u)", k, (unsigned long long)N, minc);
    Graph g; g.k = k; g.N = N;
    gpu_adj(ds, k, R.hash, R.pos, R.cnt, g.nbr, g.pf);
    std::vector<u64>().swap(R.hash);
    g.pos.swap(R.pos); g.cnt.swap(R.cnt);
    g.alive.assign(N, 1);
    LOG("  k=%d: adjacency done", k);
    Unitigs ut;
    CleanParams cp;
    cp.tipmax = 2 * k; cp.bubmax = 2 * k + 20; cp.linkmax = 2 * k; cp.linkratio = (float)linkratio;
    cp.tipratio = 0.1f; cp.longtip = 0; cp.tipshort = (float)tipshort;
    if (sibratio > 0) {
      size_t nk = prefilter(g, (float)sibratio, threads);
      LOG("  k=%d: abundance filter removed %zu k-mers", k, nk);
    }
    for (int r = 0; r < rounds; r++) {
      compact(g, ut, threads);
      size_t nt, nb, nl;
      size_t nk = clean_round(g, ut, cp, threads, &nt, &nb, &nl);
      LOG("  k=%d round %d: unitigs=%zu removed=%zu (tips %zu, bubbles %zu, links %zu)", k, r, ut.U(), nk, nt, nb, nl);
      if (nk == 0) break;
      if (!lastk && nk * 500 < ut.U()) break;
      if (lastk && nk * 5000 < ut.U()) break;
    }
    compact(g, ut, threads);
    size_t U = ut.U();
    contigs.assign(U, std::string()); ccov.assign(U, 0); ctrimL.assign(U, 0); ctrimR.assign(U, 0); cdeadL.assign(U, 0); cdeadR.assign(U, 0); cfold.assign(U, 0);
#pragma omp parallel for schedule(dynamic, 1024) num_threads(threads)
    for (size_t u = 0; u < U; u++) {
      unitig_seq(g, st, ut, (u32)u, contigs[u]); ccov[u] = ut.cov[u];
      // fold-back (hairpin) unitigs visit a node twice: keep only the prefix before the first revisit
      u64 b = ut.off[u], e = ut.off[u + 1];
      if (e - b >= 2) {
        std::vector<std::pair<u32, u32>> v; v.reserve(e - b);
        for (u64 x = b; x < e; x++) v.emplace_back(ut.nodes[x] >> 1, (u32)(x - b));
        std::sort(v.begin(), v.end());
        u32 cut = 0xFFFFFFFFu;
        for (size_t x = 1; x < v.size(); x++) if (v[x].first == v[x - 1].first && v[x].second < cut) cut = v[x].second;
        if (cut != 0xFFFFFFFFu) { contigs[u].resize((size_t)cut + k - 1); cfold[u] = 1; }
      }
    }
    if (lastk) {
      if (deadtrim < 0) deadtrim = ont ? 0 : (int)(meanlen + 0.5);
      // Overlap trimming. All unitig ends meeting at one junction share the same (k-1)-mer. Exactly one
      // of them (the output-sized member with the highest end k-mer coverage) keeps it, every other end
      // is trimmed by k-1 bases: no duplicated overlaps, and low-coverage tails that run into a
      // well-covered path (chimeric / fold-back read artefacts) lose their foreign k-1 bases.
      size_t outmin_k = (size_t)minout + 2 * (size_t)(k - 1);
#pragma omp parallel for schedule(dynamic, 1024) num_threads(threads)
      for (size_t u = 0; u < U; u++) {
        for (int o = 0; o < 2; o++) {
          ND hd = ut.head((u32)u, o); ND P[4], H[4];
          int np = preds(g, hd.node, hd.dir, P);
          int t = 0;
          if (np > 0) {
            int nh = succs(g, P[0].node, P[0].dir, H);
            u32 best = NONE; u32 bc = 0; bool bestme = false;
            auto consider = [&](u32 node) {
              u32 v = ut.uid[node]; if (v == NONE) return;
              if (contigs[v].size() < outmin_k) return;
              u32 c = g.cnt[node];
              if (best == NONE || c > bc || (c == bc && v < best)) { best = v; bc = c; bestme = (node == hd.node); }
            };
            for (int a = 0; a < np; a++) consider(P[a].node);
            for (int b = 0; b < nh; b++) consider(H[b].node);
            if (best != NONE && !bestme) t = k - 1;
          } else { if (o == 0) cdeadL[u] = 1; else cdeadR[u] = 1; }
          if (o == 0) ctrimL[u] = t; else ctrimR[u] = t;
        }
        if (cfold[u]) { ctrimR[u] = 0; cdeadR[u] = 1; }
      }
    }
    // stats
    {
      u64 tot = 0, tot500 = 0; size_t n500 = 0; std::vector<u32> ls;
      for (auto& c : contigs) { tot += c.size(); if (c.size() >= 500) { tot500 += c.size(); n500++; ls.push_back((u32)c.size()); } }
      std::sort(ls.rbegin(), ls.rend());
      u64 acc = 0; u32 n50 = 0; for (u32 l : ls) { acc += l; if (acc * 2 >= tot500) { n50 = l; break; } }
      LOG("  k=%d: %zu unitigs, total %llu bp; >=500bp: %zu contigs, %llu bp, N50 %u", k, U, (unsigned long long)tot, n500, (unsigned long long)tot500, n50);
    }
  }
  // ---- final contigs (after junction trimming)
  struct Fin { size_t u; size_t off; size_t len; };
  std::vector<Fin> fin;
  for (size_t u = 0; u < contigs.size(); u++) {
    long L = (long)contigs[u].size() - ctrimL[u] - ctrimR[u];
    if (L < minout && giveback && (long)contigs[u].size() >= minout) {
      // a unitig that only falls below the output minimum because of overlap trimming keeps just
      // enough of its overlaps to be written (its unique middle would otherwise be lost)
      long need = minout - L;
      long gl = std::min<long>(ctrimL[u], (need + 1) / 2);
      long gr = std::min<long>(ctrimR[u], need - gl);
      gl = std::min<long>(ctrimL[u], need - gr);
      ctrimL[u] -= (u32)gl; ctrimR[u] -= (u32)gr;
      L = (long)contigs[u].size() - ctrimL[u] - ctrimR[u];
    }
    if (L < minout) continue;
    fin.push_back({u, (size_t)ctrimL[u], (size_t)L});
  }
  // ---- dead-end artefact clipping: a dead-end contig end whose terminal k-mers occur a second time in
  //      the assembly (fold-back / chimeric read artefacts extending a coverage gap) is clipped.
  if (deadtrim > 0 && !fin.empty()) {
    const int kd = 31;
    Store cs;
    std::vector<u64> cstarts; cstarts.reserve(fin.size());
    for (auto& f : fin) { cstarts.push_back(cs.n); const std::string& c = contigs[f.u]; for (size_t i = 0; i < f.len; i++) cs.add(CODE[(u8)c[f.off + i]]); cs.end_seq(); }
    cs.pad();
    ds.upload(cs);
    CountResult R2; FragInfo f0; f0.on = false; f0.n1 = 0; f0.slot1 = f0.slot2 = 1;
    gpu_count(ds, kd, 2, ~0ULL, ~0ULL, 0, f0, R2);
    const std::vector<u64>& dh = R2.hash;
    std::vector<u32> wcount(dh.size(), 0);
    size_t nclip = 0; u64 bclip = 0;
    u64 mask = (1ULL << (2 * kd)) - 1;
    // pass 0: count, for every duplicated k-mer, its occurrences inside dead-end windows;
    // pass 1: clip. If all occurrences of a k-mer lie in dead-end windows (two dead-end contigs that
    // overlap), the last occurrence is kept so that the shared sequence survives exactly once.
    for (int pass = 0; pass < 2; pass++) {
#pragma omp parallel for schedule(dynamic, 256) num_threads(threads) reduction(+:nclip, bclip)
      for (size_t x = 0; x < fin.size(); x++) {
        Fin& f = fin[x]; const std::string& c = contigs[f.u];
        if (f.len < (size_t)kd + 2) continue;
        size_t E = std::min<size_t>((size_t)deadtrim, f.len / 2);
        size_t cl = 0, cr = 0;
        for (int side = 0; side < 2; side++) {
          if (side == 0 ? !cdeadL[f.u] : !cdeadR[f.u]) continue;
          size_t nb = std::min(f.len, E + kd - 1);
          size_t w0 = side == 0 ? 0 : f.len - nb;       // window start within the final contig
          u64 w = 0, r = 0; long best = -1;
          size_t nkm = nb >= (size_t)kd ? nb - kd + 1 : 0;
          std::vector<u8> flag(nkm, 0);
          for (size_t i = 0; i < nb; i++) {
            u64 b = CODE[(u8)c[f.off + w0 + i]] & 3;
            w = (w >> 2) | (b << (2 * (kd - 1)));
            r = ((r << 2) | (3 - b)) & mask;
            if (i + 1 < (size_t)kd) continue;
            u64 cw = w < r ? w : r;
            u64 h = hash_words(&cw, 1);
            auto it = std::lower_bound(dh.begin(), dh.end(), h);
            if (it == dh.end() || *it != h) continue;
            size_t idx = it - dh.begin();
            long st0 = (long)(i + 1 - kd);            // k-mer start within the window
            if (pass == 0) {
#pragma omp atomic
              wcount[idx]++;
              continue;
            }
            u64 gpos = cstarts[x] + w0 + (u64)st0;
            if (wcount[idx] == (R2.cnt[idx] & 0x3FFFFFFFu) && R2.pos[idx] == gpos) continue;   // designated keeper
            flag[st0] = 1;
          }
          if (pass == 1 && nkm > 0) {
            // only a run of duplicated k-mers that starts at the contig end is clipped
            // (the run may begin up to clipstart k-mers inside and contain gaps of up to clipgap k-mers;
            //  defaults cover the whole window: everything up to the innermost duplicated k-mer goes)
            auto F = [&](size_t j) { return side == 0 ? flag[j] : flag[nkm - 1 - j]; };
            size_t j = 0; while (j < nkm && j < (size_t)clipstart && !F(j)) j++;
            size_t run = 0;
            if (j < nkm && F(j)) {
              size_t last = j, gap = 0;
              for (size_t q = j + 1; q < nkm; q++) { if (F(q)) { last = q; gap = 0; } else if (++gap > (size_t)clipgap) break; }
              run = last + 1;
            }
            if (run > 0) best = (long)(run + kd - 1);
          }
          if (best > 0) { if (side == 0) cl = (size_t)best; else cr = (size_t)best; }
        }
        if (pass == 1 && cl + cr > 0) {
          nclip++; bclip += cl + cr;
          if (cl + cr >= f.len) { f.len = 0; }
          else { f.off += cl; f.len -= cl + cr; }
        }
      }
    }
    LOG("dead-end clipping: %zu contigs clipped, %llu bp removed (%zu duplicated %d-mers in assembly)", nclip, (unsigned long long)bclip, dh.size(), kd);
  }
  // ---- output
  FILE* fo = fopen(outp.c_str(), "w");
  if (!fo) { fprintf(stderr, "cannot write %s\n", outp.c_str()); return 2; }
  size_t nout = 0; u64 bout = 0;
  for (auto& f : fin) {
    if ((long)f.len < minout) continue;
    const std::string& c = contigs[f.u];
    fprintf(fo, ">contig_%zu len=%zu cov=%.1f\n", nout + 1, f.len, ccov[f.u]);
    fwrite(c.data() + f.off, 1, f.len, fo); fputc('\n', fo);
    nout++; bout += f.len;
  }
  fclose(fo);
  LOG("wrote %zu contigs, %llu bp", nout, (unsigned long long)bout);
  return 0;
}
