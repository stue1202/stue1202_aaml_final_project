`timescale 1ns / 1ps
// -----------------------------------------------------------------------------
// sm_unit : fused attention-score post-processing + int8 softmax (bit-exact)
//
//   z[c] = LUT[cls[c]][x[c]]        fused MUL(scale) / ADD(mask) / ADD(0)
//   p[c] = SOFTMAX(z)[c]            TFLM int8 reference arithmetic
//
// The mask operand only depends on the column, so the driver maps every mask
// value onto one of two classes, each with its own 256-entry table.
//
// Row pipeline (one row per stage):
//   S1 : 4 bytes/cycle from AXI through LUT, running maximum
//   S2 : 4 bytes/cycle, sum of the accumulator table ACC[max - z]
//   S3 : GetReciprocal(sum) with one iterative multiplier
//   S4 : 2 bytes/cycle, clamp(MBQM(EXP[max - z], scale, -exponent) - 128)
//
// Rows are 128 bytes apart on both sides; columns >= cols are ignored on input
// and written as -128 (a quantised zero) on output.
//
// Parameter block (768 words at p_addr):
//   word 0..3 class bit of column c = word[c/32] bit c%32
//   word 128..191 LUT0, 192..255 LUT1 (int8, indexed by the raw byte)
//   word 256..511 ACC, 512..767 EXP
// -----------------------------------------------------------------------------
module sm_unit (
    input             clk,
    input             rst_n,
    input             go,
    output reg        busy,
    input      [31:0] x_addr,
    input      [31:0] y_addr,
    input      [31:0] p_addr,
    input      [10:0] rows,
    input      [ 7:0] cols,          // 1..128

    output reg        arvalid,
    output reg [31:0] araddr,
    output reg [ 7:0] arlen,
    input             arready,
    input             rvalid,
    input      [31:0] rdata,
    input             rlast,
    output reg        awvalid,
    output reg [31:0] awaddr,
    output reg [ 7:0] awlen,
    input             awready,
    output reg        wvalid,
    output     [31:0] wdata,
    output     [ 3:0] wstrb,
    output reg        wlast,
    input             wready,
    input             bvalid
);
    // ------------------------------------------------------------------
    // read engine: 768 parameter words, then rows of 32 words
    // (x_addr is 128-byte aligned, so a row never crosses 4 KB)
    // ------------------------------------------------------------------
    reg         q_p, v_p;                    // still in the parameter segment
    reg  [31:0] q_addr;
    reg  [ 9:0] q_left, v_idx;
    reg  [10:0] q_row, v_row, rel_row;       // requested / received / released rows
    reg  [ 1:0] ar_out;
    wire [10:0] q_to4k = 11'd1024 - {1'b0, q_addr[11:2]};
    wire [ 9:0] q_l1   = (q_left < 10'd64) ? q_left : 10'd64;
    wire [ 9:0] q_len  = ({1'b0, q_l1} > q_to4k) ? q_to4k[9:0] : q_l1;
    wire        q_iss  = busy && !arvalid && (ar_out < 2'd2) &&
                         (q_p || (q_row != rows && (q_row - rel_row < 11'd4)));
    wire        rbeat  = busy && rvalid;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_p <= 1'b0; v_p <= 1'b0; q_addr <= 32'd0; q_left <= 10'd0; v_idx <= 10'd0;
            q_row <= 11'd0; v_row <= 11'd0; ar_out <= 2'd0;
            arvalid <= 1'b0; araddr <= 32'd0; arlen <= 8'd0;
        end else if (go) begin
            q_p <= 1'b1; v_p <= 1'b1; q_addr <= p_addr; q_left <= 10'd768; v_idx <= 10'd0;
            q_row <= 11'd0; v_row <= 11'd0; ar_out <= 2'd0; arvalid <= 1'b0;
        end else begin
            if (arvalid && arready) arvalid <= 1'b0;
            ar_out <= ar_out + (q_iss ? 2'd1 : 2'd0) - ((rbeat && rlast) ? 2'd1 : 2'd0);
            if (q_iss) begin
                arvalid <= 1'b1;
                araddr  <= q_addr;
                if (q_p) begin
                    arlen  <= q_len[7:0] - 8'd1;
                    q_left <= q_left - q_len;
                    if (q_left == q_len) begin q_p <= 1'b0; q_addr <= x_addr; end
                    else q_addr <= q_addr + {20'd0, q_len, 2'b00};
                end else begin
                    arlen  <= 8'd31;
                    q_addr <= q_addr + 32'd128;
                    q_row  <= q_row + 11'd1;
                end
            end
            if (rbeat) begin
                if (v_p) begin
                    v_idx <= (v_idx == 10'd767) ? 10'd0 : v_idx + 10'd1;
                    if (v_idx == 10'd767) v_p <= 1'b0;
                end else begin
                    v_idx <= (v_idx == 10'd31) ? 10'd0 : v_idx + 10'd1;
                    if (v_idx == 10'd31) v_row <= v_row + 11'd1;
                end
            end
        end
    end

    reg         pw;
    reg  [ 9:0] pa;
    reg  [31:0] pd;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) pw <= 1'b0; else pw <= rbeat && v_p;
    always @(posedge clk) begin pa <= v_idx; pd <= rdata; end

    reg [127:0] cls;
    always @(posedge clk)
        if (pw && pa[9:2] == 8'd0) cls[{pa[1:0], 5'd0} +: 32] <= pd;

    function [7:0] lane(input [31:0] w, input [1:0] l);
        lane = w[{l, 3'b000} +: 8];
    endfunction

    // ------------------------------------------------------------------
    // S1 : LUT + max
    // ------------------------------------------------------------------
    reg         b1_v, b2_v, b3_v;
    reg  [ 4:0] b1_j, b2_j, b3_j;
    reg  [ 1:0] b1_r, b2_r, b3_r;
    reg  [31:0] b1_d;
    wire [ 3:0] b1_cls = cls[{b1_j, 2'b00} +: 4];
    reg  [31:0] b2_z, b3_z;
    reg  [ 3:0] b1_ok, b2_ok;
    genvar g;
    generate for (g = 0; g < 4; g = g + 1) begin : lu
        (* ram_style = "distributed" *) reg [31:0] lut [0:127];
        wire [7:0] xb = b1_d[g*8 +: 8];
        wire [6:0] la = pw ? pa[6:0] : {b1_cls[g], xb[7:2]};
        wire [31:0] lw = lut[la];
        always @(posedge clk) begin
            if (pw && pa[9:7] == 3'd1) lut[la] <= pd;
            b2_z[g*8 +: 8] <= b1_ok[g] ? lane(lw, xb[1:0]) : 8'h80;
        end
    end endgenerate

    reg  signed [7:0] mx01, mx23, mx_run;
    wire signed [7:0] mx4 = (mx01 > mx23) ? mx01 : mx23;
    wire signed [7:0] mx_nx = (b3_j == 5'd0 || mx4 > mx_run) ? mx4 : mx_run;
    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin b1_v <= 1'b0; b2_v <= 1'b0; b3_v <= 1'b0; end
        else begin b1_v <= rbeat && !v_p; b2_v <= b1_v; b3_v <= b2_v; end
    end
    always @(posedge clk) begin
        b1_d <= rdata; b1_j <= v_idx[4:0]; b1_r <= v_row[1:0];
        for (i = 0; i < 4; i = i + 1) b1_ok[i] <= ({1'b0, v_idx[4:0], 2'b00} + i) < cols;
        b2_j <= b1_j; b2_r <= b1_r; b2_ok <= b1_ok;
        b3_j <= b2_j; b3_r <= b2_r; b3_z <= b2_z;
        mx01 <= ($signed(b2_z[ 7: 0]) > $signed(b2_z[15: 8])) ? b2_z[ 7: 0] : b2_z[15: 8];
        mx23 <= ($signed(b2_z[23:16]) > $signed(b2_z[31:24])) ? b2_z[23:16] : b2_z[31:24];
        if (b3_v) mx_run <= mx_nx;
    end
    // z rows: 4 x 32 words, one copy per reader
    (* ram_style = "block" *) reg [31:0] zm1 [0:127];
    (* ram_style = "block" *) reg [31:0] zm2 [0:127];
    always @(posedge clk) if (b3_v) begin
        zm1[{b3_r, b3_j}] <= b3_z;
        zm2[{b3_r, b3_j}] <= b3_z;
    end
    reg signed [7:0] max_r [0:3];            // per-row maximum
    reg  [10:0] s1_rows;                     // rows completed by S1
    always @(posedge clk) if (b3_v && b3_j == 5'd31) max_r[b3_r] <= mx_nx;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) s1_rows <= 11'd0;
        else if (go) s1_rows <= 11'd0;
        else if (b3_v && b3_j == 5'd31) s1_rows <= s1_rows + 11'd1;
    end

    // ------------------------------------------------------------------
    // S2 : sum of ACC[max - z]
    // ------------------------------------------------------------------
    reg  [10:0] s2_row;                      // row being summed
    reg         s2_run;
    reg  [ 5:0] s2_j;
    reg         s2_full;                     // s2_sum holds a finished row
    reg  [31:0] s2_out;
    reg  signed [7:0] s2_max;
    wire        s2_iss = s2_run && !s2_j[5];
    wire        s2_take;                     // S3 accepted s2_out
    reg  [31:0] z1;
    reg  [ 3:0] e_ok0, e_ok1, e_ok2;
    wire        e4_v, e4_l;
    vpipe #(.N(5)) u_e  (.clk(clk), .rst_n(rst_n), .i(s2_iss), .o(e4_v));
    vpipe #(.N(5)) u_el (.clk(clk), .rst_n(rst_n), .i(s2_iss && s2_j[4:0] == 5'd31), .o(e4_l));
    reg  [31:0] dd;
    reg  [19:0] ac [0:3];
    generate for (g = 0; g < 4; g = g + 1) begin : ac_t
        (* ram_style = "distributed" *) reg [19:0] acc_t [0:255];
        wire [7:0] aa = pw ? pa[7:0] : dd[g*8 +: 8];
        always @(posedge clk) begin
            if (pw && pa[9:8] == 2'd1) acc_t[aa] <= pd[19:0];
            dd[g*8 +: 8] <= s2_max - z1[g*8 +: 8];
            ac[g] <= e_ok2[g] ? acc_t[aa] : 20'd0;
        end
    end endgenerate
    reg  [20:0] ac01, ac23;
    reg  [21:0] ac4;
    reg  [31:0] s2_acc;
    always @(posedge clk) begin
        z1 <= zm1[{s2_row[1:0], s2_j[4:0]}];
        for (i = 0; i < 4; i = i + 1) e_ok0[i] <= ({1'b0, s2_j[4:0], 2'b00} + i) < cols;
        e_ok2 <= e_ok0;                      // aligned with dd
        ac01 <= ac[0] + ac[1];
        ac23 <= ac[2] + ac[3];
        ac4  <= ac01 + ac23;
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_row <= 11'd0; s2_run <= 1'b0; s2_j <= 6'd0; s2_full <= 1'b0; s2_acc <= 32'd0;
            s2_out <= 32'd0; s2_max <= 8'd0;
        end else if (go) begin
            s2_row <= 11'd0; s2_run <= 1'b0; s2_full <= 1'b0;
        end else begin
            if (s2_take) s2_full <= 1'b0;
            if (!s2_run) begin
                if (busy && s1_rows != s2_row && (!s2_full || s2_take)) begin
                    s2_run <= 1'b1; s2_j <= 6'd0; s2_acc <= 32'd0;
                    s2_max <= max_r[s2_row[1:0]];
                end
            end else begin
                if (s2_iss) s2_j <= s2_j + 6'd1;
                if (e4_v)   s2_acc <= s2_acc + {10'd0, ac4};
                if (e4_l) begin
                    s2_out  <= s2_acc + {10'd0, ac4};
                    s2_full <= 1'b1;
                    s2_run  <= 1'b0;
                    s2_row  <= s2_row + 11'd1;
                end
            end
        end
    end

    // ------------------------------------------------------------------
    // S3 : gemmlowp GetReciprocal (Newton-Raphson, 3 iterations)
    //   half = (sum << lz) >> 1
    //   x = 48/17 + half * (-32/17)     (Q2.29)
    //   3x: x += SatShl2(x * (1 - half * x))
    //   scale = SatShl1(x), exponent = 12 - lz + 23
    // ------------------------------------------------------------------
    reg  [ 3:0] r_st;
    reg  [ 1:0] r_it;
    reg  [ 2:0] r_w;
    reg  [31:0] r_n;                         // normalised sum
    reg  [ 4:0] r_lz;
    reg  signed [31:0] r_half, r_x, r_a, r_b;
    reg  signed [63:0] r_p1, r_p2, r_p3;
    reg  signed [31:0] r_m;
    reg  signed [31:0] r_om;
    wire signed [63:0] r_v = r_p3 + 64'sd1073741824;
    wire signed [31:0] r_q = r_v[62:31];
    // SaturatingRoundingMultiplyByPOT<2>
    wire signed [31:0] r_sh2 = (r_m > 32'sd536870911)  ? 32'sh7FFFFFFF :
                               (r_m < -32'sd536870912) ? 32'sh80000000 : (r_m <<< 2);
    reg         s3_full;
    reg  [31:0] s3_scale;
    reg  [ 4:0] s3_exp;
    reg         s4_take;
    localparam R_IDLE = 4'd0, R_NORM = 4'd1, R_HALF = 4'd2, R_X0 = 4'd3, R_MUL = 4'd4,
               R_X0D = 4'd5, R_I1 = 4'd6, R_I2 = 4'd7, R_I3 = 4'd8, R_OUT = 4'd9, R_HOLD = 4'd10;
    reg  [ 3:0] r_ret;
    assign s2_take = s2_full && (r_st == R_IDLE);

    always @(posedge clk) begin
        r_p1 <= r_a * r_b;
        r_p2 <= r_p1;
        r_p3 <= r_p2;
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_st <= R_IDLE; r_it <= 2'd0; r_w <= 3'd0; r_n <= 32'd0; r_lz <= 5'd0;
            r_half <= 32'd0; r_x <= 32'd0; r_a <= 32'd0; r_b <= 32'd0; r_m <= 32'd0; r_om <= 32'd0;
            s3_full <= 1'b0; s3_scale <= 32'd0; s3_exp <= 5'd0; r_ret <= R_IDLE;
        end else if (go) begin
            r_st <= R_IDLE; s3_full <= 1'b0;
        end else begin
            if (s4_take) s3_full <= 1'b0;
            case (r_st)
                R_IDLE: if (s2_full) begin r_n <= s2_out; r_lz <= 5'd0; r_st <= R_NORM; end
                R_NORM: begin                // up to 4 positions per cycle
                    if (r_n[31])                       r_st <= R_HALF;
                    else if (r_n[31:28] == 4'd0) begin r_n <= r_n << 4; r_lz <= r_lz + 5'd4; end
                    else                         begin r_n <= r_n << 1; r_lz <= r_lz + 5'd1; end
                end
                R_HALF: begin                // RoundingHalfSum(n - 2^31, 2^31 - 1) = n >> 1
                    r_half <= {1'b0, r_n[31:1]};
                    r_st   <= R_X0;
                end
                R_X0: begin
                    r_a <= r_half; r_b <= -32'sd1010580540;
                    r_w <= 3'd0; r_ret <= R_X0D; r_st <= R_MUL;
                end
                R_MUL: begin                 // wait for the multiplier
                    r_w <= r_w + 3'd1;
                    if (r_w == 3'd3) begin r_m <= r_q; r_st <= r_ret; end
                end
                R_X0D: begin r_x <= 32'sd1515870810 + r_m; r_it <= 2'd0; r_st <= R_I1; end
                R_I1: begin
                    r_a <= r_half; r_b <= r_x; r_w <= 3'd0; r_ret <= R_I2; r_st <= R_MUL;
                end
                R_I2: begin
                    r_a <= r_x; r_b <= 32'sd536870912 - r_m;
                    r_w <= 3'd0; r_ret <= R_I3; r_st <= R_MUL;
                end
                R_I3: begin
                    r_x  <= r_x + r_sh2;
                    r_it <= r_it + 2'd1;
                    r_st <= (r_it == 2'd2) ? R_OUT : R_I1;
                end
                R_OUT: if (!s3_full || s4_take) begin
                    s3_scale <= (r_x > 32'sd1073741823) ? 32'h7FFFFFFF : (r_x << 1);
                    s3_exp   <= 5'd3 - r_lz;     // 12 - lz + 23 = 35 - lz (mod 32)
                    s3_full  <= 1'b1;
                    r_st     <= R_IDLE;
                end
                default: r_st <= R_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------
    // S4 : outputs, two bytes per cycle
    // ------------------------------------------------------------------
    localparam L4 = 13;                      // zm2 read, diff, table (2), mbqm (9)
    reg  [10:0] s4_row, wr_rows;
    reg         s4_run;
    reg  [ 6:0] s4_k;
    reg  [30:0] s4_scale;
    reg  [ 4:0] s4_exp;
    reg  signed [7:0] s4_max;
    wire        s4_iss = s4_run && !s4_k[6];
    reg  [31:0] z4;
    reg         z4_h;
    reg  [ 7:0] de0, de1;
    wire [31:0] ev0, ev1;
    wire signed [7:0] p0, p1;
    wire        o_v;
    wire [ 5:0] o_k;
    vpipe #(.N(L4)) u_v4 (.clk(clk), .rst_n(rst_n), .i(s4_iss), .o(o_v));
    dly #(.W(6), .N(L4)) u_k4 (.clk(clk), .d(s4_k[5:0]), .q(o_k));
    always @(posedge clk) begin
        z4   <= zm2[{s4_row[1:0], s4_k[5:1]}];
        z4_h <= s4_k[0];
        de0  <= s4_max - (z4_h ? z4[23:16] : z4[ 7: 0]);
        de1  <= s4_max - (z4_h ? z4[31:24] : z4[15: 8]);
    end
    tbl2p #(.AW(8)) u_exp (.clk(clk), .we(pw && pa[9:8] == 2'd2), .wa(pa[7:0]), .wd(pd),
                           .ra(de0), .qa(ev0), .rb(de1), .qb(ev1));
    mbqm #(.AW(32)) u_p0 (.clk(clk), .a(ev0), .mult(s4_scale), .rs(s4_exp), .off(-9'sd128), .o(p0));
    mbqm #(.AW(32)) u_p1 (.clk(clk), .a(ev1), .mult(s4_scale), .rs(s4_exp), .off(-9'sd128), .o(p1));
    wire [7:0] oc0 = {1'b0, o_k, 1'b0}, oc1 = {1'b0, o_k, 1'b1};
    wire [15:0] o_d = {(oc1 < cols) ? p1 : 8'h80, (oc0 < cols) ? p0 : 8'h80};

    (* ram_style = "block" *) reg [31:0] om [0:127];
    reg [15:0] o_lo;
    always @(posedge clk) begin
        if (o_v && !o_k[0]) o_lo <= o_d;
        if (o_v &&  o_k[0]) om[{s4_row[1:0], o_k[5:1]}] <= {o_d, o_lo};
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s4_row <= 11'd0; s4_run <= 1'b0; s4_k <= 7'd0; s4_scale <= 31'd0; s4_exp <= 5'd0; s4_max <= 8'd0;
            s4_take <= 1'b0; rel_row <= 11'd0;
        end else if (go) begin
            s4_row <= 11'd0; s4_run <= 1'b0; s4_take <= 1'b0; rel_row <= 11'd0;
        end else begin
            s4_take <= 1'b0;
            if (!s4_run) begin
                if (busy && s3_full && !s4_take && (s4_row - wr_rows < 11'd4)) begin
                    s4_run <= 1'b1; s4_k <= 7'd0; s4_take <= 1'b1;
                    s4_scale <= s3_scale[30:0]; s4_exp <= s3_exp; s4_max <= max_r[s4_row[1:0]];
                end
            end else begin
                if (s4_iss) s4_k <= s4_k + 7'd1;
                if (s4_iss && s4_k[5:0] == 6'd63) rel_row <= rel_row + 11'd1;
                if (o_v && o_k == 6'd63) begin s4_run <= 1'b0; s4_row <= s4_row + 11'd1; end
            end
        end
    end

    // ------------------------------------------------------------------
    // writer: one 32-beat burst per row (y_addr is 128-byte aligned)
    // ------------------------------------------------------------------
    reg  [ 1:0] ws;
    reg  [ 5:0] w_j;
    reg  [ 1:0] b_pend;
    reg  [31:0] w_addr, om_q;
    localparam W_IDLE = 2'd0, W_AW = 2'd1, W_RD = 2'd2, W_W = 2'd3;
    wire        aw_fire = awvalid && awready;
    wire        w_fire  = wvalid && wready;
    wire [ 5:0] w_jn    = w_j + 6'd1;
    always @(posedge clk) om_q <= om[{wr_rows[1:0], w_fire ? w_jn[4:0] : w_j[4:0]}];
    assign wdata = om_q;
    assign wstrb = 4'b1111;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ws <= W_IDLE; w_j <= 6'd0; b_pend <= 2'd0; w_addr <= 32'd0; wr_rows <= 11'd0;
            awvalid <= 1'b0; awaddr <= 32'd0; awlen <= 8'd31; wvalid <= 1'b0; wlast <= 1'b0; busy <= 1'b0;
        end else if (go) begin
            ws <= W_IDLE; w_j <= 6'd0; b_pend <= 2'd0; w_addr <= y_addr; wr_rows <= 11'd0;
            awvalid <= 1'b0; wvalid <= 1'b0; busy <= 1'b1;
        end else begin
            b_pend <= b_pend + (aw_fire ? 2'd1 : 2'd0) - (bvalid ? 2'd1 : 2'd0);
            case (ws)
                W_IDLE: if (s4_row != wr_rows && b_pend < 2'd2) begin
                    awvalid <= 1'b1; awaddr <= w_addr; awlen <= 8'd31; w_addr <= w_addr + 32'd128;
                    w_j <= 6'd0; ws <= W_AW;
                end
                W_AW: if (awready) begin awvalid <= 1'b0; ws <= W_RD; end
                W_RD: begin wvalid <= 1'b1; wlast <= 1'b0; ws <= W_W; end
                W_W: if (wready) begin
                    w_j   <= w_jn;
                    wlast <= (w_j == 6'd30);
                    if (w_j == 6'd31) begin wvalid <= 1'b0; ws <= W_IDLE; wr_rows <= wr_rows + 11'd1; end
                end
            endcase
            if (busy && wr_rows == rows && ws == W_IDLE && b_pend == 2'd0) busy <= 1'b0;
        end
    end
endmodule
