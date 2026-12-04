// Bounded streaming spectral tally for g4bench (#1663).
//
// Geant4-independent so tests can compile it with any C++17 compiler. One
// SpectralTally per worker accumulates each primary's score vector at the end
// of that primary (no per-primary storage), merges across workers by addition
// and serializes once, outside the transport interval. Memory is fixed by the
// layout and batch count, independent of the number of primaries.
//
// Score fields per primary (all photon energies in keV, actual energies):
//   aggregates (15): transmitted, backscattered, side_exited, stopped,
//     transmitted_energy_keV, source_count, source_energy_keV, escape_count,
//     escape_energy_keV, escape_{entrance,downstream,side}_{count,energy_keV}
//   coarse (128): 32-bin nested source count/energy, escape count/energy
//   fine (1024): 256-bin source count/energy, escape count/energy
// Exact covariance is kept over aggregates + coarse (143 fields); fine bins
// keep sums, sums of squares, nonzero-primary counts and independent batch
// sums (batch = global primary id mod batches).
//
// Every score field also feeds PrimaryMoments (primary_moments.hh): central
// moments M2-M4, the centered scatter of aggregates + coarse, nonzero counts
// and the top kPrimaryTop scores per field, in the #1665 evidence layout.
//
// Optional bounded raw audit rows (per created photon, escape, removal and
// primary terminal) let an independent oracle recompute every accumulator.

#pragma once

#include "primary_moments.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace g4spectral
{
constexpr int kFine = 256;
constexpr int kCoarse = 32;
constexpr int kStride = kFine / kCoarse;
constexpr int kAgg = 15;
constexpr int kCov = kAgg + 4 * kCoarse;
constexpr int kFineFields = 4 * kFine;
constexpr int kTopFields = 4;  // aggregates 5..8
constexpr int kTopFirst = 5;
constexpr int kPrimaryTop = 201;  // pyrite.perf._spectral_primary.TOP
constexpr int kFormatVersion = 2;

enum Terminal : int32_t { kBack = 4, kTransmitted = 5, kSide = 6, kStopped = 7 };
enum Face : int32_t { kEntrance = 0, kDownstream = 1, kSideFace = 2 };
enum RawKind : int32_t { kCreated = 0, kEscaped = 1, kRemoved = 2 };

#pragma pack(push, 1)
struct RawPhoton
{
  int64_t primary;
  double energy_keV;
  double cosine;
  int32_t kind;
  int32_t face;
};
struct RawTerminal
{
  int64_t primary;
  int32_t terminal;
  int32_t pad;
  double exit_keV;
};
#pragma pack(pop)

struct Request
{
  char workload = 'A';  // A transport, B 4pi source, C forward source, D forward escape
  std::vector<double> edges;  // 257 fine edges [keV]
  double floor_keV = 1.;
  double min_cosine = -1.;
  bool source_cotally = true;  // D: also score creation in the acceptance
  int batches = 16;
  int top_k = 8;
  int moment_block = 512;  // primaries per PrimaryMoments block
  int64_t first_primary = 0;
  int64_t histories = 0;
  long raw_photon_capacity = 0;  // per worker; 0 disables raw audit
  long raw_terminal_capacity = 0;
};

inline uint64_t Mix(uint64_t x)
{
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint64_t DoubleBits(double v)
{
  uint64_t b;
  std::memcpy(&b, &v, sizeof b);
  return b;
}

class SpectralTally
{
 public:
  explicit SpectralTally(const Request& r)
    : req_(r), pm_(kCov + kFineFields, kCov, r.moment_block, kPrimaryTop)
  {
    if (req_.edges.size() != kFine + 1) throw std::invalid_argument("need 257 fine edges");
    for (int i = 0; i < kFine; ++i)
      if (!(req_.edges[i] < req_.edges[i + 1])) throw std::invalid_argument("edges not increasing");
    if (req_.batches < 1 || req_.top_k < 1) throw std::invalid_argument("batches/top_k < 1");
    if (std::string("ABCD").find(req_.workload) == std::string::npos)
      throw std::invalid_argument("workload must be A, B, C or D");
    cov_sum_.assign(kCov, 0.);
    cov_cross_.assign(static_cast<std::size_t>(kCov) * kCov, 0.);
    cov_nonzero_.assign(kCov, 0.);
    agg_p3_.assign(kAgg, 0.);
    agg_p4_.assign(kAgg, 0.);
    fine_sum_.assign(kFineFields, 0.);
    fine_sumsq_.assign(kFineFields, 0.);
    fine_nonzero_.assign(kFineFields, 0.);
    batch_n_.assign(req_.batches, 0.);
    batch_sum_.assign(static_cast<std::size_t>(req_.batches) * kFineFields, 0.);
    fine_.assign(kFineFields, 0.);
    touched_.reserve(64);
    raw_photons_.reserve(static_cast<std::size_t>(req_.raw_photon_capacity));
    raw_terminals_.reserve(static_cast<std::size_t>(req_.raw_terminal_capacity));
  }

  // Accumulator-only copy of a request (no raw reservation) to merge workers into.
  static SpectralTally Empty(Request r)
  {
    r.raw_photon_capacity = 0;
    r.raw_terminal_capacity = 0;
    return SpectralTally(r);
  }

  // Scoring floor, endpoint, acceptance and binning (shared by source and escape).
  // Returns the fine bin or -1 (below floor / outside acceptance); counts rejects.
  int Admit(double energy_keV, double cosine)
  {
    if (!std::isfinite(energy_keV) || energy_keV <= 0. || energy_keV > req_.edges[kFine]) {
      ++counters_.overflow;
      return -1;
    }
    if (energy_keV < req_.floor_keV) {
      ++counters_.below_floor;
      return -1;
    }
    if (!(cosine >= req_.min_cosine)) {
      ++counters_.outside_acceptance;
      return -1;
    }
    const auto it = std::upper_bound(req_.edges.begin(), req_.edges.end(), energy_keV);
    return std::min(kFine - 1, static_cast<int>(it - req_.edges.begin()) - 1);
  }

  void BeginPrimary(int64_t event_id)
  {
    if (open_) throw std::logic_error("primary already open");
    primary_ = req_.first_primary + event_id;
    if (event_id < 0 || event_id >= req_.histories) throw std::out_of_range("event id outside run");
    std::fill(agg_.begin(), agg_.end(), 0.);
    open_ = true;
    terminal_ = -1;
  }

  // Every photon the primary creates (raw audit sees it before any filter).
  // Returns true when D should track it to the boundary.
  bool Created(double energy_keV, double cosine)
  {
    Raw({primary_, energy_keV, cosine, kCreated, -1});
    ++counters_.created;
    if (req_.workload == 'A') return false;
    const int bin = Admit(energy_keV, cosine);
    if (bin < 0) return false;
    if (req_.workload != 'D' || req_.source_cotally) Score(0, bin, energy_keV);
    return req_.workload == 'D';
  }

  void Escaped(double energy_keV, double cosine, int face)
  {
    if (req_.workload != 'D') throw std::logic_error("escape outside workload D");
    if (face < kEntrance || face > kSideFace) throw std::invalid_argument("bad face");
    Raw({primary_, energy_keV, cosine, kEscaped, face});
    const int bin = Admit(energy_keV, cosine);
    if (bin < 0) throw std::logic_error("escaping photon was not admitted at creation");
    Score(2, bin, energy_keV);
    agg_[9 + 2 * face] += 1.;
    agg_[10 + 2 * face] += energy_keV;
    ++counters_.escaped;
  }

  void Removed(double energy_keV, double cosine)
  {
    Raw({primary_, energy_keV, cosine, kRemoved, -1});
    ++counters_.removed;
  }

  void Terminal(int32_t terminal, double exit_keV)
  {
    if (terminal < kBack || terminal > kStopped || terminal_ != -1)
      throw std::logic_error("invalid or repeated terminal");
    terminal_ = terminal;
    agg_[terminal == kTransmitted ? 0 : terminal == kBack ? 1 : terminal == kSide ? 2 : 3] = 1.;
    if (terminal == kTransmitted) agg_[4] = exit_keV;
    if (raw_terminals_.size() < static_cast<std::size_t>(req_.raw_terminal_capacity))
      raw_terminals_.push_back({primary_, terminal, 0, exit_keV});
    else if (req_.raw_terminal_capacity > 0)
      raw_overflow_ = true;
  }

  void EndPrimary()
  {
    if (!open_) throw std::logic_error("no open primary");
    if (terminal_ == -1) throw std::logic_error("primary ended without a terminal");
    open_ = false;
    std::array<double, kCov> v{};
    std::copy(agg_.begin(), agg_.end(), v.begin());
    // Coarse sums in ascending fine-bin order (the oracle reproduces it bitwise).
    std::sort(touched_.begin(), touched_.end());
    for (int idx : touched_) {
      const int field = idx / kFine, bin = idx % kFine;
      v[kAgg + field * kCoarse + bin / kStride] += fine_[idx];
    }
    // Exact covariance over nonzero fields only (scores are sparse).
    int nz[kCov];
    int nnz = 0;
    for (int i = 0; i < kCov; ++i)
      if (v[i] != 0.) nz[nnz++] = i;
    for (int a = 0; a < nnz; ++a) {
      const int i = nz[a];
      cov_sum_[i] += v[i];
      cov_nonzero_[i] += 1.;
      for (int b = a; b < nnz; ++b) cov_cross_[static_cast<std::size_t>(i) * kCov + nz[b]] += v[i] * v[nz[b]];
    }
    for (int i = 0; i < kAgg; ++i) {
      const double x2 = v[i] * v[i];
      agg_p3_[i] += x2 * v[i];
      agg_p4_[i] += x2 * x2;
    }
    const int batch = static_cast<int>(primary_ % req_.batches);
    batch_n_[batch] += 1.;
    double* bs = &batch_sum_[static_cast<std::size_t>(batch) * kFineFields];
    for (int idx : touched_) {
      const double x = fine_[idx];
      fine_sum_[idx] += x;
      fine_sumsq_[idx] += x * x;
      fine_nonzero_[idx] += 1.;
      bs[idx] += x;
    }
    const bool spectral_zero = v[5] == 0. && v[7] == 0.;
    if (spectral_zero) ++counters_.zero_spectral;
    for (int f = 0; f < kTopFields; ++f) PushTop(f, v[kTopFirst + f], primary_);
    entries_.clear();
    for (int a = 0; a < nnz; ++a) entries_.emplace_back(nz[a], v[nz[a]]);
    for (int idx : touched_)
      if (fine_[idx] != 0.) entries_.emplace_back(kCov + idx, fine_[idx]);
    pm_.Add(entries_);
    // Order-independent identity and score checksums (mod 2^64).
    uint64_t h = Mix(static_cast<uint64_t>(primary_));
    id_checksum_ += h;
    for (int i = 0; i < kCov; ++i) h = Mix(h ^ DoubleBits(v[i]));
    score_checksum_ += h;
    for (int idx : touched_) fine_[idx] = 0.;
    touched_.clear();
    ++n_;
  }

  void Merge(const SpectralTally& o)
  {
    if (o.req_.batches != req_.batches || o.req_.top_k != req_.top_k || o.req_.edges != req_.edges
        || o.req_.workload != req_.workload || o.req_.first_primary != req_.first_primary)
      throw std::invalid_argument("incompatible tallies");
    auto add = [](std::vector<double>& a, const std::vector<double>& b) {
      for (std::size_t i = 0; i < a.size(); ++i) a[i] += b[i];
    };
    add(cov_sum_, o.cov_sum_);
    add(cov_cross_, o.cov_cross_);
    add(cov_nonzero_, o.cov_nonzero_);
    add(agg_p3_, o.agg_p3_);
    add(agg_p4_, o.agg_p4_);
    add(fine_sum_, o.fine_sum_);
    add(fine_sumsq_, o.fine_sumsq_);
    add(fine_nonzero_, o.fine_nonzero_);
    add(batch_n_, o.batch_n_);
    add(batch_sum_, o.batch_sum_);
    for (int f = 0; f < kTopFields; ++f)
      for (const auto& e : o.top_[f]) PushTop(f, e.first, e.second);
    pm_.Merge(o.pm_);
    n_ += o.n_;
    id_checksum_ += o.id_checksum_;
    score_checksum_ += o.score_checksum_;
    counters_.Add(o.counters_);
    raw_overflow_ = raw_overflow_ || o.raw_overflow_;
    photon_steps += o.photon_steps;
    electron_steps += o.electron_steps;
  }

  // Fixed reservation per worker (raw buffers plus accumulators) in bytes.
  std::size_t ReservedBytes() const
  {
    return raw_photons_.capacity() * sizeof(RawPhoton)
           + raw_terminals_.capacity() * sizeof(RawTerminal)
           + sizeof(double)
               * (cov_sum_.size() + cov_cross_.size() + cov_nonzero_.size() + 2 * kAgg
                  + 4 * kFineFields + batch_n_.size() + batch_sum_.size())
           + pm_.FixedBytes();
  }

  // Header JSON + float64 arrays; Python reader: spectral_tally.read_tally.
  void Write(const std::string& path, const std::string& extra_json) const
  {
    std::string h = "{\"format\":\"g4bench-spectral-tally\",\"version\":" + std::to_string(kFormatVersion);
    h += ",\"workload\":\"" + std::string(1, req_.workload) + "\"";
    h += ",\"first_primary\":" + std::to_string(req_.first_primary);
    h += ",\"histories\":" + std::to_string(req_.histories);
    h += ",\"n\":" + std::to_string(n_);
    h += ",\"batches\":" + std::to_string(req_.batches);
    h += ",\"top_k\":" + std::to_string(req_.top_k);
    h += ",\"floor_keV\":" + Num(req_.floor_keV);
    h += ",\"min_cosine\":" + Num(req_.min_cosine);
    h += ",\"source_cotally\":" + std::string(req_.source_cotally ? "true" : "false");
    h += ",\"id_checksum\":\"" + Hex(id_checksum_) + "\"";
    h += ",\"score_checksum\":\"" + Hex(score_checksum_) + "\"";
    h += ",\"raw_overflow\":" + std::string(raw_overflow_ ? "true" : "false");
    h += ",\"counters\":{\"created\":" + std::to_string(counters_.created)
         + ",\"below_floor\":" + std::to_string(counters_.below_floor)
         + ",\"outside_acceptance\":" + std::to_string(counters_.outside_acceptance)
         + ",\"overflow\":" + std::to_string(counters_.overflow)
         + ",\"escaped\":" + std::to_string(counters_.escaped)
         + ",\"removed\":" + std::to_string(counters_.removed)
         + ",\"zero_spectral\":" + std::to_string(counters_.zero_spectral)
         + ",\"photon_steps\":" + std::to_string(photon_steps)
         + ",\"electron_steps\":" + std::to_string(electron_steps) + "}";
    h += ",\"edges_keV\":[";
    for (int i = 0; i <= kFine; ++i) h += (i ? "," : "") + Num(req_.edges[i]);
    h += "]";
    const PrimaryMoments pm = pm_.Flushed();
    const std::vector<double> pm_top = pm.TopRows(), pm_zeros = pm.Zeros();
    h += ",\"primary_moments\":{\"n\":" + std::to_string(pm.n())
         + ",\"width\":" + std::to_string(pm.width()) + ",\"exact\":" + std::to_string(pm.exact())
         + ",\"block\":" + std::to_string(pm.block()) + ",\"top\":" + std::to_string(pm.top())
         + ",\"buffer_bytes\":" + std::to_string(pm.BufferBytes()) + "}";
    std::vector<double> top_value, top_id;
    for (int f = 0; f < kTopFields; ++f) {
      auto t = top_[f];
      std::sort(t.begin(), t.end(), TopOrder);
      for (int k = 0; k < req_.top_k; ++k) {
        const bool have = k < static_cast<int>(t.size());
        top_value.push_back(have ? t[k].first : std::nan(""));
        top_id.push_back(have ? static_cast<double>(t[k].second) : -1.);
      }
    }
    const std::vector<std::pair<std::string, const std::vector<double>*>> arrays = {
      {"cov_sum", &cov_sum_},       {"cov_cross", &cov_cross_},     {"cov_nonzero", &cov_nonzero_},
      {"agg_p3", &agg_p3_},         {"agg_p4", &agg_p4_},           {"fine_sum", &fine_sum_},
      {"fine_sumsq", &fine_sumsq_}, {"fine_nonzero", &fine_nonzero_}, {"batch_n", &batch_n_},
      {"batch_sum", &batch_sum_},   {"top_value", &top_value},      {"top_id", &top_id},
      {"pm_mean", &pm.mean()},      {"pm_m2", &pm.m2()},            {"pm_m3", &pm.m3()},
      {"pm_m4", &pm.m4()},          {"pm_scatter", &pm.scatter()},  {"pm_zeros", &pm_zeros},
      {"pm_top", &pm_top},
    };
    h += ",\"arrays\":[";
    for (std::size_t i = 0; i < arrays.size(); ++i)
      h += (i ? ",[\"" : "[\"") + arrays[i].first + "\"," + std::to_string(arrays[i].second->size()) + "]";
    h += "]," + extra_json + "}";
    std::ofstream out(path, std::ios::binary);
    const uint64_t len = h.size();
    out.write("G4STALLY", 8);
    out.write(reinterpret_cast<const char*>(&len), sizeof len);
    out.write(h.data(), static_cast<std::streamsize>(h.size()));
    for (const auto& a : arrays)
      out.write(reinterpret_cast<const char*>(a.second->data()),
                static_cast<std::streamsize>(a.second->size() * sizeof(double)));
    if (!out) throw std::runtime_error("tally write failed: " + path);
  }

  void WriteRaw(const std::string& stem) const
  {
    std::ofstream p(stem + ".photons", std::ios::binary);
    p.write(reinterpret_cast<const char*>(raw_photons_.data()),
            static_cast<std::streamsize>(raw_photons_.size() * sizeof(RawPhoton)));
    std::ofstream t(stem + ".terminals", std::ios::binary);
    t.write(reinterpret_cast<const char*>(raw_terminals_.data()),
            static_cast<std::streamsize>(raw_terminals_.size() * sizeof(RawTerminal)));
    if (!p || !t) throw std::runtime_error("raw write failed: " + stem);
  }

  int64_t n() const { return n_; }
  bool raw_overflow() const { return raw_overflow_; }
  const Request& request() const { return req_; }
  int64_t photon_steps = 0;
  int64_t electron_steps = 0;

 private:
  struct Counters
  {
    int64_t created = 0, below_floor = 0, outside_acceptance = 0, overflow = 0, escaped = 0,
            removed = 0, zero_spectral = 0;
    void Add(const Counters& o)
    {
      created += o.created;
      below_floor += o.below_floor;
      outside_acceptance += o.outside_acceptance;
      overflow += o.overflow;
      escaped += o.escaped;
      removed += o.removed;
      zero_spectral += o.zero_spectral;
    }
  };

  static bool TopOrder(const std::pair<double, int64_t>& a, const std::pair<double, int64_t>& b)
  {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  }

  void PushTop(int f, double value, int64_t id)
  {
    if (value <= 0.) return;
    auto& t = top_[f];
    t.emplace_back(value, id);
    if (static_cast<int>(t.size()) > 2 * req_.top_k) {
      std::sort(t.begin(), t.end(), TopOrder);
      t.resize(req_.top_k);
    }
  }

  void Score(int pair, int bin, double energy_keV)
  {
    // pair 0: source, 2: escape (count field, energy field = +1)
    Touch(pair * kFine + bin, 1.);
    Touch((pair + 1) * kFine + bin, energy_keV);
    agg_[pair == 0 ? 5 : 7] += 1.;
    agg_[pair == 0 ? 6 : 8] += energy_keV;
  }

  void Touch(int idx, double x)
  {
    if (fine_[idx] == 0.) touched_.push_back(idx);
    fine_[idx] += x;
  }

  void Raw(const RawPhoton& r)
  {
    if (req_.raw_photon_capacity <= 0) return;
    if (raw_photons_.size() < static_cast<std::size_t>(req_.raw_photon_capacity))
      raw_photons_.push_back(r);
    else
      raw_overflow_ = true;
  }

  static std::string Num(double v)
  {
    char b[32];
    std::snprintf(b, sizeof b, "%.17g", v);
    return b;
  }
  static std::string Hex(uint64_t v)
  {
    char b[20];
    std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
    return b;
  }

  Request req_;
  std::vector<double> cov_sum_, cov_cross_, cov_nonzero_, agg_p3_, agg_p4_;
  std::vector<double> fine_sum_, fine_sumsq_, fine_nonzero_, batch_n_, batch_sum_;
  std::array<std::vector<std::pair<double, int64_t>>, kTopFields> top_;
  std::array<double, kAgg> agg_{};
  std::vector<double> fine_;
  std::vector<int> touched_;
  std::vector<std::pair<int, double>> entries_;
  PrimaryMoments pm_;
  std::vector<RawPhoton> raw_photons_;
  std::vector<RawTerminal> raw_terminals_;
  Counters counters_;
  int64_t primary_ = -1;
  int32_t terminal_ = -1;
  bool open_ = false;
  bool raw_overflow_ = false;
  int64_t n_ = 0;
  uint64_t id_checksum_ = 0, score_checksum_ = 0;
};
}  // namespace g4spectral
