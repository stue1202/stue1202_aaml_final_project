// Verilator testbench for NPU.v (int8 FC accelerator).
//   ./Vtb <dir> [seed]
// <dir> holds mem.hex / params.txt / expect.hex from gen_fc_test.py.
// The AXI slave model randomises every ready/valid, checks 4 KB crossings
// and W-before-AW, and the final memory image is compared word by word.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <string>
#include <vector>

#include "VNPU.h"
#include "verilated.h"

static VNPU* t;
static uint64_t cyc = 0;
double sc_time_stamp() { return (double)cyc; }
static std::vector<uint32_t> mem, expm;
static uint32_t rs = 1;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

struct Burst { uint32_t addr; uint32_t len; uint32_t beat; };
static std::deque<Burst> arq, awq;
static int r_lat = 20, b_cnt = 0;
static uint64_t rd_beats = 0, wr_beats = 0, done_pulses = 0;
static uint32_t last_out = 0;

static void fail(const char* m) {
  printf("ERROR @%llu: %s\n", (unsigned long long)cyc, m);
  exit(1);
}

static uint32_t& M(uint32_t byte_addr) {
  uint32_t i = byte_addr >> 2;
  if (i >= mem.size()) fail("AXI access outside memory");
  return mem[i];
}

// drive slave outputs for the coming cycle
static void drive() {
  t->M_AXI_ARREADY = (arq.size() < 7) && (rnd() & 3);
  bool rv = !arq.empty() && r_lat == 0 && (rnd() % 5);
  t->M_AXI_RVALID = rv;
  t->M_AXI_RDATA = rv ? M(arq.front().addr + 4 * arq.front().beat) : 0xDEADBEEF;
  t->M_AXI_RLAST = rv && (arq.front().beat == arq.front().len);
  t->M_AXI_AWREADY = (awq.size() < 7) && (rnd() & 1);
  t->M_AXI_WREADY = !awq.empty() && (rnd() & 3);
  t->M_AXI_BVALID = b_cnt > 0;
  t->M_AXI_RID = 0; t->M_AXI_RRESP = 0; t->M_AXI_BRESP = 0;
}

static void tick() {
  // second half of the cycle: clk low
  t->clk = 0; t->eval();
  // sample handshakes for this cycle
  bool ar = t->M_AXI_ARVALID && t->M_AXI_ARREADY;
  bool r  = t->M_AXI_RVALID && t->M_AXI_RREADY;
  bool aw = t->M_AXI_AWVALID && t->M_AXI_AWREADY;
  bool w  = t->M_AXI_WVALID && t->M_AXI_WREADY;
  bool b  = t->M_AXI_BVALID && t->M_AXI_BREADY;
  uint32_t araddr = t->M_AXI_ARADDR, arlen = t->M_AXI_ARLEN;
  uint32_t awaddr = t->M_AXI_AWADDR, awlen = t->M_AXI_AWLEN;
  uint32_t wdata = t->M_AXI_WDATA; bool wlast = t->M_AXI_WLAST;
  uint32_t wstrb = t->M_AXI_WSTRB;
  if (w && wstrb == 0) fail("W beat with empty strobe");
  if (t->M_AXI_ARVALID && ((araddr & 0xFFF) + 4 * (arlen + 1) > 0x1000)) fail("AR crosses 4KB");
  if (t->M_AXI_AWVALID && ((awaddr & 0xFFF) + 4 * (awlen + 1) > 0x1000)) fail("AW crosses 4KB");
  if (t->M_AXI_ARVALID && (araddr & 3)) fail("AR unaligned");
  if (t->M_AXI_AWVALID && (awaddr & 3)) fail("AW unaligned");
  if (t->NPU_done) { ++done_pulses; last_out = t->NPU_out; }

  t->clk = 1; t->eval();
  ++cyc;

  // update slave state
  if (r) {
    ++rd_beats;
    Burst& f = arq.front();
    if (f.beat == f.len) { arq.pop_front(); r_lat = rnd() & 15; }
    else ++f.beat;
  }
  if (ar) arq.push_back({araddr, arlen, 0});
  if (r_lat) --r_lat;
  if (b) --b_cnt;
  if (w) {
    if (awq.empty()) fail("W beat before AW");
    Burst& f = awq.front();
    uint32_t bm = 0;
    for (int i = 0; i < 4; ++i) if (wstrb & (1u << i)) bm |= 0xFFu << (8 * i);
    uint32_t& dst = M(f.addr + 4 * f.beat);
    dst = (dst & ~bm) | (wdata & bm);
    ++wr_beats;
    if ((f.beat == f.len) != wlast) fail("WLAST mismatch");
    if (wlast) { awq.pop_front(); ++b_cnt; }
    else ++f.beat;
  }
  if (aw) awq.push_back({awaddr, awlen, 0});
  // the NPU's SmartConnect port is configured for 2 outstanding reads/writes
  if (arq.size() > 2) fail("more than 2 outstanding reads");
  if (awq.size() + (size_t)b_cnt > 2) fail("more than 2 outstanding writes");
  drive();
}

static uint32_t cmd(int f3, int f7, uint32_t a, uint32_t b, uint64_t limit = 400000000ull) {
  t->funct3_i = f3; t->funct7_i = f7; t->rs1_i = a; t->rs2_i = b;
  t->NPU_start = 1;
  uint64_t before = done_pulses;
  tick();
  t->NPU_start = 0;
  uint64_t c0 = cyc;
  while (done_pulses == before) {
    tick();
    if (cyc - c0 > limit) fail("command timeout");
  }
  // make sure no second pulse follows
  for (int i = 0; i < 3; ++i) tick();
  if (done_pulses != before + 1) fail("extra NPU_done pulse");
  return last_out;
}

static std::vector<uint32_t> load_hex(const std::string& p) {
  std::ifstream f(p);
  if (!f) { printf("cannot open %s\n", p.c_str()); exit(1); }
  std::vector<uint32_t> v;
  std::string s;
  while (f >> s) v.push_back((uint32_t)strtoul(s.c_str(), nullptr, 16));
  return v;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  if (argc < 2) { printf("usage: Vtb <dir> [seed]\n"); return 1; }
  std::string dir = argv[1];
  if (argc > 2) rs = (uint32_t)atoi(argv[2]) * 2654435761u + 1;
  mem = load_hex(dir + "/mem.hex");
  expm = load_hex(dir + "/expect.hex");
  // copy-unit test if cp_params.txt exists
  bool cp = std::ifstream(dir + "/cp_params.txt").good();
  // feed-forward pair with zero-column skipping if pair_params.txt exists
  bool pair = std::ifstream(dir + "/pair_params.txt").good();
  std::vector<uint32_t> p = load_hex(dir + (cp ? "/cp_params.txt" : pair ? "/pair_params.txt" : "/params.txt"));
  if (p.size() != (cp ? 9u : pair ? 31u : 15u) || mem.size() != expm.size()) fail("bad input files");

  t = new VNPU;
  t->rst_n = 0; t->NPU_start = 0;
  drive();
  for (int i = 0; i < 5; ++i) tick();
  t->rst_n = 1;
  for (int i = 0; i < 5; ++i) tick();

  if (cmd(0, 5, 10, 20) != 35) fail("compute op");

  uint32_t npu_cycles = 0;
  for (int run = 0; run < 2 && cp; ++run) {
    for (int i = 0; i < 8; i += 2) cmd(3, 34 + i, p[i], p[i + 1]);
    cmd(3, 42, p[8], 0);
    cmd(7, 0, 0, 0);                              // CP_START
    npu_cycles = cmd(5, 0, 0, 0);                 // WAIT
  }
  // {FC, mode bits of config 15}: record, then skip with / without the grouped
  // weights, with X from the previous run or (second run in a row) from memory
  static const int seq[][2] = {{0, 4}, {1, 24}, {1, 24}, {1, 8}, {0, 4}, {1, 8}, {0, 4}, {1, 24}, {0, 0}, {1, 0}};
  uint32_t pc[10] = {0}; unsigned long long pr[10] = {0};
  for (int run = 0; run < 10 && pair; ++run) {
    const uint32_t* q = &p[15 * seq[run][0]];
    for (uint32_t i = 0; i < q[4] * q[6]; i += 4) mem[(q[3] + i) >> 2] = rnd();   // must be rewritten
    for (int i = 0; i < 14; i += 2) cmd(3, i, q[i], q[i + 1]);
    cmd(3, 14, q[14], seq[run][1]);
    cmd(3, 44, q[6], 64);
    cmd(3, 46, seq[run][1] & 16 ? p[30] : 0, 0);
    unsigned long long r0 = rd_beats;
    cmd(4, 0, 0, 0);
    pc[run] = cmd(5, 0, 0, 0); pr[run] = rd_beats - r0;
    for (uint32_t i = 0; i < q[4] * q[6]; i += 4)
      if (mem[(q[3] + i) >> 2] != expm[(q[3] + i) >> 2]) {
        printf("FAIL pair run %d (fc %d mode %d): byte %u got %08x exp %08x\n", run, seq[run][0], seq[run][1], i,
               mem[(q[3] + i) >> 2], expm[(q[3] + i) >> 2]);
        return 1;
      }
  }
  for (int run = 0; run < 2 && !cp && !pair; ++run) {
    cmd(3, 0, p[0], p[1]);
    cmd(3, 2, p[2], p[3]);
    cmd(3, 4, p[4], p[5]);
    cmd(3, 6, p[6], p[7]);
    cmd(3, 8, p[8], p[9]);
    cmd(3, 10, p[10], p[11]);
    cmd(3, 12, p[12], p[13]);
    cmd(3, 14, p[14], 0);
    cmd(3, 44, p[6], 64);                         // row / tile stride
    cmd(4, 0, 0, 0);
    npu_cycles = cmd(5, 0, 0, 0);
  }
  if (cmd(1, 0, p[0] & ~3u, 0) != mem[p[0] >> 2]) fail("debug read");
  cmd(2, 0, 0, 0x12345678);                       // debug write to word 0
  if (mem[0] != 0x12345678) fail("debug write");
  mem[0] = expm[0];

  size_t errs = 0;
  for (size_t i = 0; i < mem.size(); ++i) {
    if (mem[i] != expm[i]) {
      if (errs < 10)
        printf("MISMATCH word %zu (addr %06zx): got %08x exp %08x\n", i, i * 4, mem[i], expm[i]);
      ++errs;
    }
  }
  if (errs) { printf("FAIL %zu word mismatches\n", errs); return 1; }
  if (pair)
    printf("PASS  pair  FC2 cycles/read beats: grouped+tap %u/%llu grouped %u/%llu dense %u/%llu dense+rec %u/%llu plain %u/%llu\n",
           pc[1], pr[1], pc[2], pr[2], pc[3], pr[3], pc[5], pr[5], pc[9], pr[9]);
  else if (cp)
    printf("PASS  CP words=%u rows=%u planes=%u  npu_cycles=%u  rd_beats=%llu wr_beats=%llu\n",
           p[2], p[3], p[4], npu_cycles, (unsigned long long)rd_beats,
           (unsigned long long)wr_beats);
  else
    printf("PASS  M=%u K=%u N=%u  npu_cycles=%u  rd_beats=%llu wr_beats=%llu\n",
           p[4], p[5], p[6], npu_cycles, (unsigned long long)rd_beats,
           (unsigned long long)wr_beats);
  delete t;
  return 0;
}
