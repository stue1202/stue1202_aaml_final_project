`timescale 1ns / 1ps
// -----------------------------------------------------------------------------
// fc_pe : one processing element of the 1-D systolic FC array.
//
// Each PE owns one token row X[r][0..K-1] (int8) in a private BRAM bank and
// computes, for the weight column pair (n0, n1) that streams past it,
//   acc0 = sum_k X[r][k] * W[n0][k]      acc1 = sum_k X[r][k] * W[n1][k]
// with ONE DSP48 multiply per cycle: the two weight bytes travel packed as
//   pk = w1 * 2^16 + w0   (25-bit signed)
// and p = x * pk = x*w1 * 2^16 + x*w0.  Since |x*w0| <= 2^14 the low product
// is the signed low 16 bits of p, and x*w1 = (p >> 16) + p[15].
// In single-column mode the head sends w1 = 0 and acc1 is ignored.
//
// The packed weight, its k index and the control flags move one PE per cycle
// (out_* = registered copy of in_*).
//
// Pipeline inside the PE (relative to in_* being valid at cycle t):
//   t   : BRAM read of word in_ka[10:2]
//   t+1 : byte select -> x / pk operand registers (DSP A/B regs)
//   t+2 : multiply (MREG)
//   t+3 : product register (PREG)
//   t+4 : split + accumulate
//   t+5 : on the last k, hold0/hold1 <= acc0/acc1
// Final sums are parked in hold0/hold1 and later moved into two drain shift
// chains (sh0 / sh1) by a single parallel-load pulse.
// -----------------------------------------------------------------------------
module fc_pe (
    input             clk,
    input             rst_n,

    // systolic weight stream in / out
    input      [24:0] in_w,
    input      [10:0] in_ka,
    input             in_vld,
    input             in_first,
    input             in_last,
    output reg [24:0] out_w,
    output reg [10:0] out_ka,
    output reg        out_vld,
    output reg        out_first,
    output reg        out_last,

    // X bank load port (one 32-bit word = 4 int8 per write)
    input             ld_en,
    input      [ 8:0] ld_addr,
    input      [31:0] ld_data,

    // drain shift chains
    input             par_load,
    input      [31:0] sh_in0,
    input      [31:0] sh_in1,
    output reg [31:0] sh_out0,
    output reg [31:0] sh_out1,
    output            cap_o
);
    // ---------------- X bank: 512 x 32 = 2 KB (one RAMB18) ----------------
    (* ram_style = "block" *) reg [31:0] bank [0:511];
    reg [31:0] rdw;
    always @(posedge clk) begin
        if (ld_en) bank[ld_addr] <= ld_data;
        rdw <= bank[in_ka[10:2]];
    end

    // ---------------- pass-through to the next PE ----------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_vld   <= 1'b0;
            out_first <= 1'b0;
            out_last  <= 1'b0;
        end else begin
            out_vld   <= in_vld;
            out_first <= in_first;
            out_last  <= in_last;
        end
    end
    always @(posedge clk) begin
        out_w  <= in_w;
        out_ka <= in_ka;
    end

    // ---------------- stage 1 : align weight with BRAM data ----------------
    reg [24:0] w1;
    reg [ 1:0] bs1;
    reg        v1, f1, l1;
    always @(posedge clk) begin
        w1  <= in_w;
        bs1 <= in_ka[1:0];
    end

    reg [7:0] x1;
    always @(*) begin
        case (bs1)
            2'd0: x1 = rdw[ 7: 0];
            2'd1: x1 = rdw[15: 8];
            2'd2: x1 = rdw[23:16];
            default: x1 = rdw[31:24];
        endcase
    end

    // ---------------- stages 2..4 : DSP48 (A/B reg, M reg, P reg) ----------------
    reg signed [ 7:0] xr;
    reg signed [24:0] wr;
    (* use_dsp = "yes" *) reg signed [32:0] m3;
    reg signed [32:0] p4;
    always @(posedge clk) begin
        xr <= x1;
        wr <= w1;
        m3 <= xr * wr;
        p4 <= m3;
    end

    reg v2, v3, v4, f2, f3, f4, l2, l3, l4;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0; f1 <= 1'b0; l1 <= 1'b0;
            v2 <= 1'b0; f2 <= 1'b0; l2 <= 1'b0;
            v3 <= 1'b0; f3 <= 1'b0; l3 <= 1'b0;
            v4 <= 1'b0; f4 <= 1'b0; l4 <= 1'b0;
        end else begin
            v1 <= in_vld; f1 <= in_first; l1 <= in_last;
            v2 <= v1; f2 <= f1; l2 <= l1;
            v3 <= v2; f3 <= f2; l3 <= l2;
            v4 <= v3; f4 <= f3; l4 <= l3;
        end
    end

    // ---------------- stage 5 : split + accumulate ----------------
    wire signed [15:0] lo = p4[15:0];
    wire signed [16:0] hi = p4[32:16] + {16'd0, p4[15]};
    reg  signed [31:0] acc0, acc1;
    reg                l5;
    always @(posedge clk) begin
        if (v4) begin
            acc0 <= (f4 ? 32'sd0 : acc0) + {{16{lo[15]}}, lo};
            acc1 <= (f4 ? 32'sd0 : acc1) + {{15{hi[16]}}, hi};
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) l5 <= 1'b0;
        else        l5 <= v4 & l4;
    end

    // ---------------- result park + drain chains ----------------
    reg [31:0] hold0, hold1;
    always @(posedge clk) begin
        if (l5) begin
            hold0 <= acc0;
            hold1 <= acc1;
        end
        sh_out0 <= par_load ? hold0 : sh_in0;
        sh_out1 <= par_load ? hold1 : sh_in1;
    end
    assign cap_o = l5;
endmodule
