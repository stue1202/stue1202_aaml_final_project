`timescale 1ns / 1ps
// -----------------------------------------------------------------------------
// fc_pe : one processing element of the 1-D systolic array, 2 MACs per clk.
//
// Each PE owns one token row X[r][0..K-1] (int8) in a private BRAM bank and
// computes the dot products with FOUR weight columns n0..n3 per pass, using
// one DSP48. A slot lasts two clk cycles (phase ph = 0, 1), one product pair per
// cycle; everything except the multiplier advances when ph = 1. In the notes
// below "cycle" means such a two-clk slot.
//
// Weight stream (one 32-bit word per slot, 4 slots per group of 4 k values):
//   slot s = in_ka[1:0]:  s[1] selects the column pair (n0,n1) / (n2,n3),
//                         s[0] selects k+0,k+1 / k+2,k+3
//   in_w = {o[k+1], e[k+1], o[k], e[k]}   e: even column + 128 (unsigned),
//                                         o: odd column (signed)
// Every clk multiplies x[k] by the packed operand o * 2^17 + e, and the
// DSP accumulates the 4 products of one pair:
//   P = So * 2^17 + Se,   Se: 18-bit signed, So: 18-bit signed.
// The fields overlap in one bit; the parity of So is tracked next to the DSP
// (par), which gives Se[17] = P[17] ^ So[0] and So = P[34:17] + Se[17].
//
// The four running sums share one adder and circulate in a 4-deep ring
// (acc -> SRL), one column per slot.  After the last group the sums enter two
// drain chains towards PE 0 (columns 0,1 -> chain 0, columns 2,3 -> chain 1).
// PE r finishes r cycles after PE 0 and is r hops away, so its results reach
// the output 2r cycles after PE 0's and never collide.
//
// The even columns carry an extra 128 * sum_k X[r][k], removed by the row
// constant in mm_array.
// Timing (in_* of slot 0 valid in cycle t): BRAM word t+1, P complete at the
// end of t+4, acc = column c in t+6+c.
// -----------------------------------------------------------------------------
module fc_pe #(parameter AW = 28) (
    input               clk,
    input               ph_n,       // phase of the next clk cycle

    // systolic weight stream in / out
    input      [31:0]   in_w,
    input      [10:0]   in_ka,
    input               in_first,   // first group of a pass
    input               in_last,    // last group of a pass (qualified with valid)
    output reg [31:0]   out_w,
    output reg [10:0]   out_ka,
    output reg          out_first,
    output reg          out_last,

    // X bank load port (one 32-bit word = 4 int8 per write)
    input               ld_en,
    input      [ 8:0]   ld_addr,
    input      [31:0]   ld_data,
    input      [ 3:0]   ld_be,

    // drain chains
    input      [AW-1:0] sh_in0,
    input      [AW-1:0] sh_in1,
    output reg [AW-1:0] sh_out0,
    output reg [AW-1:0] sh_out1
);
    initial begin out_first = 1'b0; out_last = 1'b0; end

    // ---------------- X bank: 512 x 32 = 2 KB (one RAMB18) ----------------
    (* ram_style = "block" *) reg [31:0] bank [0:511];
    reg [31:0] rdw;
    reg        ph;                          // second clk cycle of a slot
    initial ph = 1'b0;
    always @(posedge clk) ph <= ph_n;
    always @(posedge clk) begin
        if (ld_en && ld_be[0]) bank[ld_addr][ 7: 0] <= ld_data[ 7: 0];
        if (ld_en && ld_be[1]) bank[ld_addr][15: 8] <= ld_data[15: 8];
        if (ld_en && ld_be[2]) bank[ld_addr][23:16] <= ld_data[23:16];
        if (ld_en && ld_be[3]) bank[ld_addr][31:24] <= ld_data[31:24];
        if (ph) rdw <= bank[in_ka[10:2]];
    end
    always @(posedge clk) if (ph) begin
        out_w     <= in_w;
        out_ka    <= in_ka;
        out_first <= in_first;
        out_last  <= in_last;
    end

    // ---------------- control delays: cd[i] = out_* delayed by i+1 ----------------
    reg [3:0] c1, c2, c3, c4, c5;            // {last, first, slot}
    initial begin c1 = 0; c2 = 0; c3 = 0; c4 = 0; c5 = 0; end
    always @(posedge clk) if (ph) begin
        c1 <= {out_last, out_first, out_ka[1:0]};
        c2 <= c1; c3 <= c2; c4 <= c3; c5 <= c4;
    end

    // ---------------- multiply-accumulate (DSP48), every clk ----------------
    reg signed [ 7:0] xq1, xq2;
    reg signed [24:0] wq1, wq2;
    reg signed [32:0] mq;
    (* use_dsp = "yes" *) reg signed [47:0] pq;
    reg               ld;
    reg        [ 7:0] xm;
    always @(*) begin
        case ({out_ka[0], ph})
            2'd0:    xm = rdw[ 7: 0];
            2'd1:    xm = rdw[15: 8];
            2'd2:    xm = rdw[23:16];
            default: xm = rdw[31:24];
        endcase
    end
    wire [15:0] wm = ph ? out_w[31:16] : out_w[15:0];
    always @(posedge clk) begin
        xq1 <= xm;
        wq1 <= {wm[15:8], 9'd0, wm[7:0]};
        xq2 <= xq1;
        wq2 <= wq1;
        mq  <= xq2 * wq2;
        ld  <= !c1[0] && !ph;                // first product of a group
        if (ld) pq <= {{15{mq[32]}}, mq};
        else    pq <= pq + {{15{mq[32]}}, mq};
    end

    // parity of So
    wire pa = out_ka[0] ? ((rdw[16] & out_w[8]) ^ (rdw[24] & out_w[24]))
                        : ((rdw[ 0] & out_w[8]) ^ (rdw[ 8] & out_w[24]));
    reg  pa1, pa2, pa3;
    always @(posedge clk) if (ph) begin
        pa1 <= pa;
        pa2 <= pa1 ^ pa;
        pa3 <= pa2;
    end

    // ---------------- accumulate once per slot ----------------
    reg  [34:0]          pc;
    reg                  pp;
    always @(posedge clk) begin
        if (ph && !c3[0]) begin
            pc <= pq[34:0];
            pp <= pa3;
        end
    end
    wire                 s17 = pc[17] ^ pp;
    wire signed [17:0]   add = c4[0] ? pc[34:17] : {s17, pc[16:0]};
    wire                 cin = c4[0] & s17;
    reg  signed [AW-1:0] acc, r1, r2, r3;
    always @(posedge clk) if (ph) begin
        acc <= (c4[2] ? {AW{1'b0}} : r3) + {{(AW-18){add[17]}}, add} + {{(AW-1){1'b0}}, cin};
        r1  <= acc; r2 <= r1; r3 <= r2;
    end

    // ---------------- drain chains ----------------
    wire ins0 = c5[3] & ~c5[1];
    wire ins1 = c5[3] &  c5[1];
    always @(posedge clk) if (ph) begin
        sh_out0 <= ins0 ? acc : sh_in0;
        sh_out1 <= ins1 ? acc : sh_in1;
    end
endmodule
