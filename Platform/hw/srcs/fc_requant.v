`timescale 1ns / 1ps
// -----------------------------------------------------------------------------
// fc_requant : bit-exact int8 output stage of TFLM
//   reference_integer_ops::FullyConnected (int8, per-tensor quantisation)
//
//   a   = acc + cc                      (cc = bias[n] + input_offset*sum_k W[n][k])
//   a   = a * (1 << left_shift)         (int32 wrap)
//   q   = SaturatingRoundingDoublingHighMul(a, mult)
//           = (a*mult + nudge) / 2^31   (C division: truncate toward zero)
//   r   = RoundingDivideByPOT(q, right_shift)
//   out = clamp(r + output_offset, act_min, act_max)
//
// Fully pipelined, one result per cycle, latency 8.  A user tag travels with
// each sample.
// -----------------------------------------------------------------------------
module fc_requant #(
    parameter TAGW = 21
) (
    input                    clk,
    input                    rst_n,
    input                    i_v,
    input      [31:0]        i_acc,
    input      [31:0]        i_cc,
    input      [TAGW-1:0]    i_tag,
    input      [31:0]        mult,
    input      [31:0]        shift,     // signed, >0 = left shift
    input      [31:0]        out_off,
    input      [31:0]        act_min,
    input      [31:0]        act_max,
    output reg               o_v,
    output reg [7:0]         o_q,
    output reg [TAGW-1:0]    o_tag,
    output reg [31:0]        o_raw      // MBQM result before offset / clamp
);
    // shift decomposition (static during a run)
    wire              sh_pos = ~shift[31] && (shift != 32'd0);
    wire [4:0]        lsh    = sh_pos ? shift[4:0] : 5'd0;
    wire [31:0]       nsh    = -shift;
    wire [4:0]        rsh    = sh_pos ? 5'd0 : nsh[4:0];

    reg [7:0]         v;
    reg [TAGW-1:0]    t0, t1, t2, t3, t4, t5, t6;

    reg signed [31:0] a0, a1;
    reg signed [63:0] p2, p3, v4;
    reg signed [31:0] q5, r6;

    // stage 0 : add column constant
    // stage 1 : left shift
    // stage 2/3 : 32x32 signed multiply (2 regs so it maps onto DSP cascade)
    // stage 4 : add nudge
    // stage 5 : truncating divide by 2^31
    // stage 6 : rounding divide by power of two
    // stage 7 : offset + clamp
    wire signed [63:0] nudge   = p3[63] ? (64'sd1 - 64'sd1073741824) : 64'sd1073741824;
    wire signed [63:0] fl5     = v4 >>> 31;
    wire               rnd_up5 = v4[63] && (v4[30:0] != 31'd0);

    wire [31:0]        mask6   = (32'd1 << rsh) - 32'd1;
    wire [31:0]        rem6    = q5 & mask6;
    wire [31:0]        thr6    = (mask6 >> 1) + {31'd0, q5[31]};
    wire signed [31:0] sr6     = q5 >>> rsh;

    wire signed [31:0] o7      = r6 + $signed(out_off);
    wire signed [31:0] c7a     = (o7 < $signed(act_min)) ? $signed(act_min) : o7;
    wire signed [31:0] c7      = (c7a > $signed(act_max)) ? $signed(act_max) : c7a;

    // valid pipeline: i_v -> v[0] (a0) ... v[6] (r6) -> o_v (o_q)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v   <= 8'd0;
            o_v <= 1'b0;
        end else begin
            v   <= {v[6:0], i_v};
            o_v <= v[6];
        end
    end

    always @(posedge clk) begin
        a0 <= $signed(i_acc) + $signed(i_cc);                 t0 <= i_tag;
        a1 <= a0 <<< lsh;                                     t1 <= t0;
        p2 <= $signed(a1) * $signed(mult);                    t2 <= t1;
        p3 <= p2;                                             t3 <= t2;
        v4 <= p3 + nudge;                                     t4 <= t3;
        q5 <= rnd_up5 ? (fl5[31:0] + 32'd1) : fl5[31:0];      t5 <= t4;
        r6 <= sr6 + ((rem6 > thr6) ? 32'sd1 : 32'sd0);        t6 <= t5;
        o_q   <= c7[7:0];
        o_raw <= r6;
        o_tag <= t6;
    end
endmodule
