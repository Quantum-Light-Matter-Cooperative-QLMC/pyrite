// Test driver for spectral_tally.hh (#1663); not part of the g4bench target.
//
//   tally_driver OUT_STEM < events.txt
//
// Input lines: "request WORKLOAD FLOOR MIN_COS COTALLY BATCHES TOP_K FIRST N RAWP RAWT",
// "edges E0 .. E256", optional "moment_block K", then per worker "W k", and per primary "P event",
// "C energy cosine", "E energy cosine face", "R energy cosine", "T terminal exit",
// "END". Workers are merged in index order into OUT_STEM.tally; raw rows go to
// OUT_STEM.w<k>.{photons,terminals}.

#include "spectral_tally.hh"

#include <iostream>
#include <map>
#include <memory>
#include <sstream>

int main(int argc, char** argv)
{
  if (argc != 2) return 2;
  const std::string stem = argv[1];
  g4spectral::Request req;
  std::map<int, std::unique_ptr<g4spectral::SpectralTally>> workers;
  g4spectral::SpectralTally* cur = nullptr;
  std::string line;
  try {
    while (std::getline(std::cin, line)) {
      std::istringstream in(line);
      std::string op;
      in >> op;
      if (op == "request") {
        int cotally;
        in >> req.workload >> req.floor_keV >> req.min_cosine >> cotally >> req.batches >> req.top_k
            >> req.first_primary >> req.histories >> req.raw_photon_capacity
            >> req.raw_terminal_capacity;
        req.source_cotally = cotally != 0;
      } else if (op == "moment_block") {
        in >> req.moment_block;
      } else if (op == "edges") {
        double e;
        while (in >> e) req.edges.push_back(e);
      } else if (op == "W") {
        int k;
        in >> k;
        auto& slot = workers[k];
        if (!slot) slot = std::make_unique<g4spectral::SpectralTally>(req);
        cur = slot.get();
      } else if (op == "P") {
        long long e;
        in >> e;
        cur->BeginPrimary(e);
      } else if (op == "C") {
        double e, c;
        in >> e >> c;
        cur->Created(e, c);
      } else if (op == "E") {
        double e, c;
        int f;
        in >> e >> c >> f;
        cur->Escaped(e, c, f);
      } else if (op == "R") {
        double e, c;
        in >> e >> c;
        cur->Removed(e, c);
      } else if (op == "T") {
        int t;
        double x;
        in >> t >> x;
        cur->Terminal(t, x);
      } else if (op == "END") {
        cur->EndPrimary();
      } else if (!op.empty()) {
        std::cerr << "bad op " << op << "\n";
        return 2;
      }
    }
    if (workers.empty()) return 2;
    auto total = g4spectral::SpectralTally::Empty(req);
    for (const auto& [k, w] : workers) total.Merge(*w);
    for (const auto& [k, w] : workers) w->WriteRaw(stem + ".w" + std::to_string(k));
    std::size_t reserved = 0;
    for (const auto& [k, w] : workers) reserved += w->ReservedBytes();
    total.Write(stem + ".tally", "\"source\":\"tally_driver\",\"workers\":"
                                     + std::to_string(workers.size()) + ",\"reserved_bytes\":"
                                     + std::to_string(reserved));
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 3;
  }
  return 0;
}
