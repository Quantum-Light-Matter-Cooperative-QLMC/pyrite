// Mergeable per-primary central moments for the #1665 spectral evidence schema.
//
// Geant4-independent port of pyrite.perf._spectral_primary._Moments. Each
// primary contributes one nonnegative score vector, given as its nonzero
// entries. Primaries are buffered in blocks of at most `block`; a block is
// reduced with two passes about its own mean (zero entries contribute
// analytically, so the cost is O(width + nonzero entries)), then merged into
// the running sums with the same pairwise update as the Python reducer:
// mean, central sums M2-M4 for every column, the centered scatter of the
// leading `exact` columns, nonzero counts and the largest `top` scores per
// column. Merging is order-independent up to floating-point rounding.
//
// Memory is fixed by width, exact and block apart from two bounded buffers:
// per-column top candidates (at most top + top / 4 + 1 values, reserved on a
// column's first score) and the block's nonzero
// entries (at most block * width). Capacities never shrink, so BufferBytes
// is their peak allocation.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace g4spectral
{
class PrimaryMoments
{
 public:
  PrimaryMoments(int width, int exact, int block, int top)
    : width_(width), exact_(exact), block_(block), top_(top)
  {
    if (width < 1 || exact < 1 || exact > width || block < 1 || top < 1)
      throw std::invalid_argument("invalid primary moment layout");
    for (auto* v : {&mean_, &m2_, &m3_, &m4_, &bsum_}) v->assign(width_, 0.);
    nonzero_.assign(width_, 0);
    bcount_.assign(width_, 0);
    scatter_.assign(Square(), 0.);
    bcross_.assign(Square(), 0.);
    cand_.resize(width_);
  }

  // One complete primary: positive (column, score) entries in strictly
  // increasing column order. Zero-score primaries pass an empty list.
  void Add(const std::vector<std::pair<int, double>>& entries)
  {
    for (std::size_t a = 0; a < entries.size(); ++a) {
      const auto [i, x] = entries[a];
      if (i < 0 || i >= width_ || !(x > 0.) || (a > 0 && entries[a - 1].first >= i))
        throw std::invalid_argument("invalid primary score");
      bsum_[i] += x;
      ++bcount_[i];
      flat_.emplace_back(i, x);
      PushTop(i, x);
      if (i >= exact_) continue;
      for (std::size_t b = a; b < entries.size(); ++b) {
        const auto [j, y] = entries[b];
        if (j < exact_) bcross_[Upper(i, j)] += x * y;
      }
    }
    if (++bn_ == block_) Flush();
  }

  // Reduce the buffered partial block (no-op when empty).
  void Flush()
  {
    if (bn_ == 0) return;
    const double n = static_cast<double>(bn_);
    PrimaryMoments b(width_, exact_, 1, 1);  // block statistics only
    b.n_ = bn_;
    for (int i = 0; i < width_; ++i) b.mean_[i] = bsum_[i] / n;
    for (const auto& [i, x] : flat_) {
      const double d = x - b.mean_[i], d2 = d * d;
      b.m2_[i] += d2;
      b.m3_[i] += d2 * d;
      b.m4_[i] += d2 * d2;
    }
    for (int i = 0; i < width_; ++i) {
      // Primaries with a zero score sit at -mean.
      const double z = static_cast<double>(bn_ - bcount_[i]), m = b.mean_[i], m2 = m * m;
      b.m2_[i] += z * m2;
      b.m3_[i] -= z * m2 * m;
      b.m4_[i] += z * m2 * m2;
      b.nonzero_[i] = bcount_[i];
    }
    for (int i = 0; i < exact_; ++i)
      for (int j = i; j < exact_; ++j) {
        const double c = i == j ? b.m2_[i] : bcross_[Upper(i, j)] - n * b.mean_[i] * b.mean_[j];
        b.scatter_[Upper(i, j)] = c;
        b.scatter_[Upper(j, i)] = c;
      }
    MergeStats(b);
    std::fill(bsum_.begin(), bsum_.end(), 0.);
    std::fill(bcount_.begin(), bcount_.end(), 0);
    std::fill(bcross_.begin(), bcross_.end(), 0.);
    flat_.clear();
    bn_ = 0;
  }

  // Merge another worker's (or shard's) sums; both partial blocks are reduced.
  void Merge(PrimaryMoments o)
  {
    if (o.width_ != width_ || o.exact_ != exact_ || o.top_ != top_)
      throw std::invalid_argument("incompatible primary moments");
    Flush();
    o.Flush();
    MergeStats(o);
    for (int i = 0; i < width_; ++i)
      for (double x : o.cand_[i]) PushTop(i, x);
  }

  PrimaryMoments Flushed() const
  {
    PrimaryMoments copy = *this;
    copy.Flush();
    return copy;
  }

  // Outputs below describe reduced blocks only: call them on Flushed().
  // Largest `top` scores per column, ascending, as rows x width (row-major),
  // with min(n, top) rows; zero scores fill columns with fewer positives.
  std::vector<double> TopRows() const
  {
    const int rows = static_cast<int>(std::min<int64_t>(n_, top_));
    std::vector<double> out(static_cast<std::size_t>(rows) * width_, 0.);
    for (int i = 0; i < width_; ++i) {
      auto c = cand_[i];
      std::sort(c.begin(), c.end(), std::greater<double>());
      const int keep = std::min<int>(rows, static_cast<int>(c.size()));
      for (int k = 0; k < keep; ++k) out[static_cast<std::size_t>(rows - 1 - k) * width_ + i] = c[k];
    }
    return out;
  }

  std::vector<double> Zeros() const
  {
    std::vector<double> z(width_);
    for (int i = 0; i < width_; ++i) z[i] = static_cast<double>(n_ - nonzero_[i]);
    return z;
  }

  std::size_t FixedBytes() const
  {
    return sizeof(double) * (6 * static_cast<std::size_t>(width_) + 2 * Square())
           + sizeof(int64_t) * 2 * static_cast<std::size_t>(width_);
  }
  // Allocated top-candidate and block-entry buffers.
  std::size_t BufferBytes() const
  {
    std::size_t values = 0;
    for (const auto& c : cand_) values += c.capacity();
    return values * sizeof(double) + flat_.capacity() * sizeof(std::pair<int, double>);
  }

  int64_t n() const { return n_ + bn_; }
  int width() const { return width_; }
  int exact() const { return exact_; }
  int block() const { return block_; }
  int top() const { return top_; }
  const std::vector<double>& mean() const { return mean_; }
  const std::vector<double>& m2() const { return m2_; }
  const std::vector<double>& m3() const { return m3_; }
  const std::vector<double>& m4() const { return m4_; }
  const std::vector<double>& scatter() const { return scatter_; }

 private:
  std::size_t Square() const { return static_cast<std::size_t>(exact_) * exact_; }
  std::size_t Upper(int i, int j) const { return static_cast<std::size_t>(i) * exact_ + j; }

  void PushTop(int i, double x)
  {
    auto& c = cand_[i];
    const std::size_t limit = static_cast<std::size_t>(top_ + top_ / 4 + 1);
    if (c.capacity() < limit) c.reserve(limit);
    if (c.size() == limit) {
      std::nth_element(c.begin(), c.begin() + top_, c.end(), std::greater<double>());
      c.resize(top_);
    }
    c.push_back(x);
  }

  // Pairwise update of _Moments.merge: expand each side's central sums about
  // the combined mean, using the old M2 and M3 in the higher-order terms.
  void MergeStats(const PrimaryMoments& o)
  {
    if (o.n_ == 0) return;
    if (n_ == 0) {
      mean_ = o.mean_;
      m2_ = o.m2_;
      m3_ = o.m3_;
      m4_ = o.m4_;
      scatter_ = o.scatter_;
      nonzero_ = o.nonzero_;
      n_ = o.n_;
      return;
    }
    const double a = static_cast<double>(n_), b = static_cast<double>(o.n_), n = a + b;
    const double cross = a * b / n, wa = a / n, wb = b / n;
    std::vector<double> delta(width_);
    for (int i = 0; i < width_; ++i) {
      const double d = o.mean_[i] - mean_[i], d2 = d * d;
      delta[i] = d;
      m4_[i] += o.m4_[i] + d2 * d2 * cross * (a * a - a * b + b * b) / (n * n)
                + 6. * d2 * (wa * wa * o.m2_[i] + wb * wb * m2_[i])
                + 4. * d * (wa * o.m3_[i] - wb * m3_[i]);
      m3_[i] += o.m3_[i] + d2 * d * cross * (a - b) / n + 3. * d * (wa * o.m2_[i] - wb * m2_[i]);
      m2_[i] += o.m2_[i] + d2 * cross;
      mean_[i] += d * wb;
      nonzero_[i] += o.nonzero_[i];
    }
    for (int i = 0; i < exact_; ++i)
      for (int j = 0; j < exact_; ++j)
        scatter_[Upper(i, j)] += o.scatter_[Upper(i, j)] + delta[i] * delta[j] * cross;
    n_ += o.n_;
  }

  int width_, exact_, block_, top_;
  int64_t n_ = 0, bn_ = 0;
  std::vector<double> mean_, m2_, m3_, m4_, scatter_;
  std::vector<int64_t> nonzero_;
  std::vector<double> bsum_, bcross_;
  std::vector<int64_t> bcount_;
  std::vector<std::pair<int, double>> flat_;
  std::vector<std::vector<double>> cand_;
};
}  // namespace g4spectral
