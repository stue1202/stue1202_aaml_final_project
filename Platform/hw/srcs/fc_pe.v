`timescale 1ns / 1ps
// -----------------------------------------------------------------------------
// fc_pe : one processing element of the 1-D systolic FC array.
//
// Each PE owns one token row X[r][0..K-1] (int8) in a private BRAM bank and
// computes   acc = sum_k X[r][k] * W[n][k]   for the weight column that
// streams past it.  The weight byte, its k index and the control flags move
// one PE per cycle (out_* = registered copy of in_*), so there is no
// high-fanout broadcast net: PE r sees column n exactly r cycles after PE 0.
//
// Pipeline inside the PE (relative to in_* being valid at cycle t):
//   t   : BRAM read of word in_ka[10:2]
//   t+1 : byte select, register weight      -> multiply
//   t+2 : product register (m2)             -> accumulate
//   t+3 : acc updated; on the last k, hold <= acc at the next edge
// The final sum is parked in `hold` and later moved into the drain shift
// chain (sh_*) by a single parallel-load pulse.
// -----------------------------------------------------------------------------
module fc_pe (
    input             clk,
    input             rst_n,

    // systolic weight stream in / out
    input      [ 7:0] in_w,
    input      [10:0] in_ka,
    input             in_vld,
    input             in_first,
    input             in_last,
    output reg [ 7:0] out_w,
    output reg [10:0] out_ka,
    output reg        out_vld,
    output reg        out_first,
    output reg        out_last,

    // X bank load port (one 32-bit word = 4 int8 per write)
    input             ld_en,
    input      [ 8:0] ld_addr,
    input      [31:0] ld_data,

    // drain shift chain
    input             par_load,
    input      [31:0] sh_in,
    output reg [31:0] sh_out,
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
    reg [7:0] w1;
    reg [1:0] bs1;
    reg       v1, f1, l1;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0; f1 <= 1'b0; l1 <= 1'b0;
        end else begin
            v1 <= in_vld; f1 <= in_first; l1 <= in_last;
        end
    end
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

    // ---------------- stage 2 : multiply ----------------
    reg signed [15:0] m2;
    reg               v2, f2, l2;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v2 <= 1'b0; f2 <= 1'b0; l2 <= 1'b0;
        end else begin
            v2 <= v1; f2 <= f1; l2 <= l1;
        end
    end
    always @(posedge clk) begin
        m2 <= $signed(x1) * $signed(w1);
    end

    // ---------------- stage 3 : accumulate ----------------
    reg signed [31:0] acc;
    reg               l3;
    always @(posedge clk) begin
        if (v2) acc <= (f2 ? 32'sd0 : acc) + {{16{m2[15]}}, m2};
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) l3 <= 1'b0;
        else        l3 <= v2 & l2;
    end

    // ---------------- result park + drain chain ----------------
    reg [31:0] hold;
    always @(posedge clk) begin
        if (l3) hold <= acc;
        sh_out <= par_load ? hold : sh_in;
    end
    assign cap_o = l3;
endmodule
