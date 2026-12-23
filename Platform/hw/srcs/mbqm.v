`timescale 1ns / 1ps
// -----------------------------------------------------------------------------
// mbqm : compact TFLM MultiplyByQuantizedMultiplier + zero point + int8 clamp
//        (non-positive shifts only, positive multiplier)
//
//   q = SaturatingRoundingDoublingHighMul(a, mult) = (a*mult + 2^30) >>> 31
//       (for mult > 0 the reference's sign-dependent nudge followed by a
//        truncating division is exactly this floor)
//   r = RoundingDivideByPOT(q, rs) = (q + 2^(rs-1) - (q < 0)) >>> rs   (rs > 0)
//   o = clamp(r + off, -128, 127)
//
// One result per cycle, latency 9. mult / rs / off must be static while
// samples are in flight.
// -----------------------------------------------------------------------------
module mbqm #(
    parameter AW = 18                       // width of the signed operand
) (
    input                        clk,
    input      signed [AW-1:0]   a,
    input             [30:0]     mult,
    input             [ 4:0]     rs,        // right shift (0..31)
    input      signed [ 8:0]     off,
    output reg signed [ 7:0]     o
);
    reg  signed [AW-1:0]    a0;
    reg  signed [31:0]      m0;
    reg  signed [AW+31:0]   p1, p2, p3;
    reg  signed [AW+0:0]    q4, q5;
    reg  signed [AW+1:0]    s6;
    reg  signed [AW+0:0]    r7;
    wire signed [AW+31:0]   v4  = p3 + $signed({{(AW){1'b0}}, 1'b0, 1'b1, 30'd0});
    wire signed [AW+1:0]    x6  = {q5, 1'b0};
    wire signed [AW+1:0]    r6  = s6 + 1;
    wire signed [AW+2:0]    t8  = r7 + off;
    always @(posedge clk) begin
        m0 <= {1'b0, mult};
        a0 <= a;
        p1 <= a0 * m0;
        p2 <= p1;
        p3 <= p2;
        q4 <= v4[AW+31:31];
        q5 <= q4 + ((q4[AW] && rs != 5'd0) ? -1 : 0);
        s6 <= x6 >>> rs;
        r7 <= r6[AW+1:1];
        o  <= (t8 > 127) ? 8'sd127 : (t8 < -128) ? -8'sd128 : t8[7:0];
    end
endmodule

// fixed delay line (maps onto SRLs)
module dly #(parameter W = 8, parameter N = 1) (
    input clk, input [W-1:0] d, output [W-1:0] q
);
    reg [W-1:0] sr [0:N-1];
    integer i;
    always @(posedge clk) begin
        sr[0] <= d;
        for (i = 1; i < N; i = i + 1) sr[i] <= sr[i-1];
    end
    assign q = sr[N-1];
endmodule

// dual-port table: port A read/write, port B read only; read latency 2
module tbl2p #(parameter AW = 10, parameter W = 32) (
    input clk,
    input we, input [AW-1:0] wa, input [W-1:0] wd,
    input [AW-1:0] ra, output reg [W-1:0] qa,
    input [AW-1:0] rb, output reg [W-1:0] qb
);
    (* ram_style = "block" *) reg [W-1:0] mem [0:(1<<AW)-1];
    reg [W-1:0] a1, b1;
    wire [AW-1:0] aa = we ? wa : ra;
    always @(posedge clk) begin
        if (we) mem[aa] <= wd;
        a1 <= mem[aa];
        qa <= a1;
    end
    always @(posedge clk) begin
        b1 <= mem[rb];
        qb <= b1;
    end
endmodule
