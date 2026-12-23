`timescale 1ns / 1ps
// -----------------------------------------------------------------------------
// ln_unit : fused residual ADD + LayerNormalization, bit-exact with the
//           11-op int8 TFLM sub-graph it replaces.
//
//   x[c] = ADD(a[c], b[c])
//   m    = MEAN(x)
//   v    = MEAN(SQUARED_DIFFERENCE(x, m))
//   s    = RSQRT(ADD(v, eps))                       (256-entry table)
//   g[c] = MUL(s, gamma[c])
//   y[c] = ADD(MUL(x[c], g[c]), SUB(beta[c], MUL(m, g[c])))
//
// Every intermediate is requantised to int8 exactly like the reference
// kernels.  The two MEANs are monotonic step functions of the integer row sum
// (the reference evaluates them in float), so they are evaluated as a binary
// search over 255 thresholds precomputed by the driver.
//
// Three rows are in flight: P0 (ADD, sum of x) works on row t, P1 (squared
// differences) on row t-1 and P2 (scale / shift) on row t-2, one element per
// cycle each.
//
// Parameter block (3072 words at p_addr):
//   word   0..25   multipliers / shifts / offsets (see `hdr` below)
//   word  32..95   s table   (256 x int8, indexed by v)
//   word  96..223  gamma     (512 x int8)
//   page 1 TA  2 TB  3 TH1  4 TMB  5 TQ  6 TH2  7 TYA  8 TYD  9 TSB  10/11 TBETA
//   (pages of 256 words; tables are indexed by the raw int8 byte)
// Constraints: cols % 4 == 0, 4 <= cols <= 512, all addresses 4-byte aligned.
// -----------------------------------------------------------------------------
module ln_unit (
    input             clk,
    input             rst_n,
    input             go,
    output reg        busy,

    input      [31:0] a_addr,
    input      [31:0] b_addr,
    input      [31:0] y_addr,
    input      [31:0] p_addr,
    input      [ 9:0] rows,          // 1..1023
    input      [ 9:0] cols,          // bytes
    input      [ 1:0] rep,           // {B, A} is a single row used for every row (at most one)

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
    wire [7:0] rw = cols[9:2];               // words per row (1..128)

    // ------------------------------------------------------------------
    // read engine : parameter block, then row A / row B alternating
    // ------------------------------------------------------------------
    localparam SG_P = 2'd0, SG_A = 2'd1, SG_B = 2'd2, SG_X = 2'd3;
    reg  [ 1:0] q_sg, v_sg;                  // request / receive segment
    reg  [ 9:0] q_row, v_row;
    reg  [31:0] q_addr, q_a, q_b;
    reg  [11:0] q_left, v_idx;
    reg  [ 1:0] ar_out;
    reg  [ 9:0] rows_used;                   // raw rows consumed by P0
    reg  [ 9:0] rows_loaded;

    wire [10:0] q_to4k = 11'd1024 - {1'b0, q_addr[11:2]};
    wire [11:0] q_l1   = (q_left < 12'd64) ? q_left : 12'd64;
    wire [11:0] q_len  = (q_l1 > {1'b0, q_to4k}) ? {1'b0, q_to4k} : q_l1;
    wire        q_room = (q_sg == SG_P) || (q_row - rows_used < 10'd2);
    wire        q_iss  = busy && !arvalid && (q_sg != SG_X) && (ar_out < 2'd2) && q_room;
    wire        rbeat  = busy && rvalid;
    wire        v_last = (v_sg == SG_P) ? (v_idx == 12'd3071) : (v_idx == {4'd0, rw} - 12'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_sg <= SG_X; v_sg <= SG_X; q_row <= 10'd0; v_row <= 10'd0;
            q_addr <= 32'd0; q_a <= 32'd0; q_b <= 32'd0; q_left <= 12'd0; v_idx <= 12'd0;
            ar_out <= 2'd0; arvalid <= 1'b0; araddr <= 32'd0; arlen <= 8'd0; rows_loaded <= 10'd0;
        end else if (go) begin
            q_sg <= SG_P; v_sg <= SG_P; q_row <= 10'd0; v_row <= 10'd0;
            q_addr <= p_addr; q_left <= 12'd3072; v_idx <= 12'd0;
            q_a <= a_addr; q_b <= b_addr;
            ar_out <= 2'd0; arvalid <= 1'b0; rows_loaded <= 10'd0;
        end else begin
            if (arvalid && arready) arvalid <= 1'b0;
            ar_out <= ar_out + (q_iss ? 2'd1 : 2'd0) - ((rbeat && rlast) ? 2'd1 : 2'd0);
            if (q_iss) begin
                arvalid <= 1'b1;
                araddr  <= q_addr;
                arlen   <= q_len[7:0] - 8'd1;
                if (q_len == q_left) begin
                    q_left <= {4'd0, rw};
                    case (q_sg)
                        SG_P: begin q_sg <= SG_A; q_addr <= q_a; end
                        SG_A: begin
                            q_a <= q_a + {22'd0, cols};
                            if (rep[1] && q_row != 10'd0) begin      // B stays in its buffer
                                q_addr <= q_a + {22'd0, cols};
                                q_row  <= q_row + 10'd1;
                                q_sg   <= (q_row == rows - 10'd1) ? SG_X : SG_A;
                            end else begin
                                q_sg <= SG_B; q_addr <= q_b;
                            end
                        end
                        default: begin
                            q_b    <= q_b + {22'd0, cols};
                            q_addr <= rep[0] ? q_b + {22'd0, cols} : q_a;
                            q_row  <= q_row + 10'd1;
                            q_sg   <= (q_row == rows - 10'd1) ? SG_X : rep[0] ? SG_B : SG_A;
                        end
                    endcase
                end else begin
                    q_addr <= q_addr + {18'd0, q_len, 2'b00};
                    q_left <= q_left - q_len;
                end
            end
            if (rbeat) begin
                v_idx <= v_last ? 12'd0 : v_idx + 12'd1;
                if (v_last) begin
                    case (v_sg)
                        SG_P: v_sg <= SG_A;
                        SG_A: if (rep[1] && v_row != 10'd0) begin
                            v_sg        <= (v_row == rows - 10'd1) ? SG_X : SG_A;
                            v_row       <= v_row + 10'd1;
                            rows_loaded <= rows_loaded + 10'd1;
                        end else v_sg <= SG_B;
                        default: begin
                            v_sg        <= (v_row == rows - 10'd1) ? SG_X : rep[0] ? SG_B : SG_A;
                            v_row       <= v_row + 10'd1;
                            rows_loaded <= rows_loaded + 10'd1;
                        end
                    endcase
                end
            end
        end
    end

    // registered parameter write port
    reg         pw;
    reg  [11:0] pa;
    reg  [31:0] pd;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) pw <= 1'b0; else pw <= rbeat && (v_sg == SG_P);
    always @(posedge clk) begin pa <= v_idx; pd <= rdata; end
    wire [3:0] pg = pa[11:8];

    reg [31:0] hdr [0:31];
    always @(posedge clk) if (pw && pg == 4'd0 && pa[7:5] == 3'd0) hdr[pa[4:0]] <= pd;

    // raw row buffers (two rows each)
    (* ram_style = "block" *) reg [31:0] ra_mem [0:255];
    (* ram_style = "block" *) reg [31:0] rb_mem [0:255];
    always @(posedge clk) begin
        if (rbeat && v_sg == SG_A) ra_mem[{v_row[0] && !rep[0], v_idx[6:0]}] <= rdata;
        if (rbeat && v_sg == SG_B) rb_mem[{v_row[0] && !rep[1], v_idx[6:0]}] <= rdata;
    end

    // ------------------------------------------------------------------
    // step control
    // ------------------------------------------------------------------
    reg  [ 9:0] t;                           // P0 row of the current step
    reg         run;                         // a step is executing
    reg         act0, act1, act2;            // stage has a row in this step
    reg         done0, done1, done2;
    reg  [ 9:0] c;                           // issue counter
    reg  [ 9:0] out_rows, wr_rows;           // rows produced by P2 / written
    reg         steps_done;
    wire        iss    = run && (c != cols);
    wire        want0  = (t < rows);
    wire        want1  = (t >= 10'd1) && (t <= rows);
    wire        want2  = (t >= 10'd2);
    wire        ready  = busy && !run && !steps_done &&
                         (!want0 || rows_loaded > t) &&
                         (!want2 || (out_rows - wr_rows < 10'd2));
    wire        step_end = run && (c == cols) && (done0 || !act0) && (done1 || !act1) && (done2 || !act2);

    reg  signed [7:0] m_new, m_p1, m_p2, s_new, s_p2;
    reg  signed [31:0] tmb_new, tmb_p1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            t <= 10'd0; run <= 1'b0; act0 <= 1'b0; act1 <= 1'b0; act2 <= 1'b0; c <= 10'd0;
            out_rows <= 10'd0; steps_done <= 1'b1; rows_used <= 10'd0;
            m_p1 <= 8'd0; m_p2 <= 8'd0; s_p2 <= 8'd0; tmb_p1 <= 32'd0;
        end else if (go) begin
            t <= 10'd0; run <= 1'b0; c <= 10'd0; out_rows <= 10'd0; steps_done <= 1'b0;
            rows_used <= 10'd0;
        end else if (ready) begin
            run <= 1'b1; c <= 10'd0;
            act0 <= want0; act1 <= want1; act2 <= want2;
        end else if (run) begin
            if (iss) c <= c + 10'd1;
            if (step_end) begin
                run <= 1'b0;
                t   <= t + 10'd1;
                if (act0) rows_used <= rows_used + 10'd1;
                if (act2) out_rows  <= out_rows + 10'd1;
                if (t == rows + 10'd1) steps_done <= 1'b1;
                m_p1 <= m_new; tmb_p1 <= tmb_new;
                m_p2 <= m_p1;  s_p2   <= s_new;
            end
        end
    end

    // ------------------------------------------------------------------
    // tables
    // ------------------------------------------------------------------
    function [7:0] lane(input [31:0] w, input [1:0] l);
        lane = w[{l, 3'b000} +: 8];
    endfunction

    // T1 : TA(0) TB(1) TH1(2) TMB(3)
    wire [ 9:0] t1_ra, t1_rb;
    wire [31:0] t1_qa, t1_qb;
    wire [ 3:0] pg1 = pg - 4'd1;
    tbl2p #(.AW(10)) u_t1 (.clk(clk), .we(pw && pg >= 4'd1 && pg <= 4'd4), .wa({pg1[1:0], pa[7:0]}), .wd(pd),
                           .ra(t1_ra), .qa(t1_qa), .rb(t1_rb), .qb(t1_qb));
    // T2 : TQ(0) TH2(1)
    wire [ 8:0] t2_ra, t2_rb;
    wire [31:0] t2_qa, t2_qb;
    tbl2p #(.AW(9)) u_t2 (.clk(clk), .we(pw && (pg == 4'd5 || pg == 4'd6)), .wa({pg == 4'd6, pa[7:0]}), .wd(pd),
                          .ra(t2_ra), .qa(t2_qa), .rb(t2_rb), .qb(t2_qb));
    // T3 : TYA(0) TYD(1)
    wire [ 8:0] t3_ra, t3_rb;
    wire [31:0] t3_qa, t3_qb;
    tbl2p #(.AW(9)) u_t3 (.clk(clk), .we(pw && (pg == 4'd7 || pg == 4'd8)), .wa({pg == 4'd8, pa[7:0]}), .wd(pd),
                          .ra(t3_ra), .qa(t3_qa), .rb(t3_rb), .qb(t3_qb));
    // T4 : TSB(0) - TBETA(2,3)
    wire [ 9:0] t4_ra, t4_rb;
    wire [31:0] t4_qa, t4_qb;
    tbl2p #(.AW(10)) u_t4 (.clk(clk), .we(pw && (pg >= 4'd9 && pg <= 4'd11)),
                           .wa({pg != 4'd9, pg == 4'd11, pa[7:0]}), .wd(pd),
                           .ra(t4_ra), .qa(t4_qa), .rb(t4_rb), .qb(t4_qb));
    // s table and gamma (distributed RAM)
    (* ram_style = "distributed" *) reg [31:0] stab [0:63];
    (* ram_style = "distributed" *) reg [31:0] gmem [0:127];
    wire [7:0] pa_g = pa[7:0] - 8'd96;
    always @(posedge clk) begin
        if (pw && pg == 4'd0 && pa[7:0] >= 8'd32 && pa[7:0] < 8'd96) stab[pa[5:0] ^ 6'd32] <= pd;
        if (pw && pg == 4'd0 && pa[7:0] >= 8'd96 && pa[7:0] < 8'd224) gmem[pa_g[6:0]] <= pd;
    end

    // x row buffer: 4 rows x 512 bytes, one copy per reader
    (* ram_style = "block" *) reg [7:0] xm1 [0:2047];
    (* ram_style = "block" *) reg [7:0] xm2 [0:2047];
    wire        xw;
    wire [10:0] xwa;
    wire [ 7:0] xwd;
    always @(posedge clk) if (xw) begin xm1[xwa] <= xwd; xm2[xwa] <= xwd; end

    // ------------------------------------------------------------------
    // P0 : x = ADD(a, b), row sum, m = MEAN
    //   c0 raw read | c1 lane | c2..3 table | c4 add | mbqm (9)
    // ------------------------------------------------------------------
    localparam L0 = 14;
    reg [31:0] ra_q, rb_q;
    reg [ 1:0] l1;
    reg [ 7:0] a2, b2;
    reg signed [31:0] s0sum;
    always @(posedge clk) begin
        ra_q <= ra_mem[{t[0] && !rep[0], c[8:2]}];
        rb_q <= rb_mem[{t[0] && !rep[1], c[8:2]}];
        l1   <= c[1:0];
        a2   <= lane(ra_q, l1);
        b2   <= lane(rb_q, l1);
        s0sum <= $signed(t1_qa) + $signed(t1_qb);
    end
    wire signed [7:0] x_q;
    mbqm #(.AW(30)) u_add (.clk(clk), .a(s0sum[29:0]), .mult(hdr[0][30:0]), .rs(hdr[1][4:0]),
                           .off(hdr[2][8:0]), .o(x_q));
    wire       v0;
    wire [8:0] c0d;
    vpipe #(.N(L0)) u_v0 (.clk(clk), .rst_n(rst_n), .i(iss && act0), .o(v0));
    dly #(.W(9), .N(L0)) u_c0 (.clk(clk), .d(c[8:0]), .q(c0d));
    assign xw = v0; assign xwa = {t[1:0], c0d}; assign xwd = x_q;

    reg signed [17:0] sum0;
    reg               sr0_go;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) sr0_go <= 1'b0;
        else        sr0_go <= v0 && (c0d == cols[8:0] - 9'd1);
    end
    always @(posedge clk) begin
        if (ready)   sum0 <= 18'sd0;
        else if (v0) sum0 <= sum0 + x_q;
    end
    // search TH1, then fetch TMB[m]
    reg        sr0_b, sr0_t;
    reg  [2:0] sr0_bit;
    reg  [1:0] sr0_ph;
    reg  [7:0] sr0_pos;
    wire [7:0] sr0_idx = sr0_pos + (8'd1 << sr0_bit) - 8'd1;
    assign t1_ra = {2'b00, a2};
    assign t1_rb = sr0_t ? {2'b11, m_new} : sr0_b ? {2'b10, sr0_idx} : {2'b01, b2};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sr0_b <= 1'b0; sr0_t <= 1'b0; done0 <= 1'b0; sr0_bit <= 3'd7; sr0_ph <= 2'd0; sr0_pos <= 8'd0;
            m_new <= 8'd0; tmb_new <= 32'd0;
        end else begin
            if (ready) done0 <= 1'b0;
            if (sr0_go) begin sr0_b <= 1'b1; sr0_bit <= 3'd7; sr0_ph <= 2'd0; sr0_pos <= 8'd0; end
            else if (sr0_b) begin
                sr0_ph <= sr0_ph + 2'd1;
                if (sr0_ph == 2'd3) begin
                    if (sum0 >= $signed(t1_qb[17:0])) sr0_pos <= sr0_pos + (8'd1 << sr0_bit);
                    sr0_bit <= sr0_bit - 3'd1;
                    if (sr0_bit == 3'd0) begin sr0_b <= 1'b0; sr0_t <= 1'b1; end
                end
            end else if (sr0_t) begin
                sr0_ph <= sr0_ph + 2'd1;
                if (sr0_ph == 2'd0) m_new <= sr0_pos ^ 8'h80;    // -128 + count
                if (sr0_ph == 2'd3) begin
                    tmb_new <= t1_qb;
                    sr0_t   <= 1'b0;
                    done0   <= 1'b1;
                end
            end
        end
    end

    // ------------------------------------------------------------------
    // P1 : squared differences, row sum, v = MEAN, s = table[v]
    //   c0 x read | c1..2 table | c3 diff | c4..5 square | mbqm (9)
    // ------------------------------------------------------------------
    localparam L1 = 15;
    wire [1:0] tm1 = t[1:0] - 2'd1;
    wire [1:0] tm2 = t[1:0] - 2'd2;
    reg  [7:0] x1;
    reg  signed [16:0] df;
    reg  signed [33:0] sq1, sq2;
    always @(posedge clk) begin
        x1  <= xm1[{tm1, c[8:0]}];
        df  <= t2_qa[16:0] - tmb_p1[16:0];
        sq1 <= df * df;
        sq2 <= sq1;
    end
    assign t2_ra = {1'b0, x1};
    wire signed [7:0] sq_q;
    mbqm #(.AW(32)) u_sqd (.clk(clk), .a(sq2[31:0]), .mult(hdr[3][30:0]), .rs(hdr[4][4:0]),
                           .off(hdr[5][8:0]), .o(sq_q));
    wire       v1;
    wire [8:0] c1d;
    vpipe #(.N(L1)) u_v1 (.clk(clk), .rst_n(rst_n), .i(iss && act1), .o(v1));
    dly #(.W(9), .N(L1)) u_c1 (.clk(clk), .d(c[8:0]), .q(c1d));
    reg signed [17:0] sum1;
    reg               sr1_go;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) sr1_go <= 1'b0;
        else        sr1_go <= v1 && (c1d == cols[8:0] - 9'd1);
    end
    always @(posedge clk) begin
        if (ready)   sum1 <= 18'sd0;
        else if (v1) sum1 <= sum1 + sq_q;
    end
    reg        sr1_b, sr1_t;
    reg  [2:0] sr1_bit;
    reg  [1:0] sr1_ph;
    reg  [7:0] sr1_pos;
    wire [7:0] sr1_idx = sr1_pos + (8'd1 << sr1_bit) - 8'd1;
    wire [7:0] v_byte  = sr1_pos ^ 8'h80;
    assign t2_rb = {1'b1, sr1_idx};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sr1_b <= 1'b0; sr1_t <= 1'b0; done1 <= 1'b0; sr1_bit <= 3'd7; sr1_ph <= 2'd0; sr1_pos <= 8'd0;
            s_new <= 8'd0;
        end else begin
            if (ready) done1 <= 1'b0;
            if (sr1_go) begin sr1_b <= 1'b1; sr1_bit <= 3'd7; sr1_ph <= 2'd0; sr1_pos <= 8'd0; end
            else if (sr1_b) begin
                sr1_ph <= sr1_ph + 2'd1;
                if (sr1_ph == 2'd3) begin
                    if (sum1 >= $signed(t2_qb[17:0])) sr1_pos <= sr1_pos + (8'd1 << sr1_bit);
                    sr1_bit <= sr1_bit - 3'd1;
                    if (sr1_bit == 3'd0) begin sr1_b <= 1'b0; sr1_t <= 1'b1; end
                end
            end else if (sr1_t) begin
                s_new <= lane(stab[v_byte[7:2]], v_byte[1:0]);
                sr1_t <= 1'b0;
                done1 <= 1'b1;
            end
        end
    end

    // ------------------------------------------------------------------
    // P2 : g = s*gamma, a = x*g, b = m*g, d = beta - b, y = a + d
    // ------------------------------------------------------------------
    // c0: gamma read | c1: offsets | c2: product | mbqm(9) -> g at 12
    reg [7:0] gm1;
    reg signed [9:0] so, go2;
    reg signed [17:0] pg3;
    always @(posedge clk) begin
        gm1 <= lane(gmem[c[8:2]], c[1:0]);
        so  <= s_p2 + $signed(hdr[9][8:0]);
        go2 <= $signed(gm1) + $signed(hdr[10][8:0]);
        pg3 <= so * go2;
    end
    wire signed [7:0] g_q;
    mbqm #(.AW(18)) u_g (.clk(clk), .a(pg3), .mult(hdr[6][30:0]), .rs(hdr[7][4:0]), .off(hdr[8][8:0]), .o(g_q));
    // x aligned with g: x read (1) + delay
    localparam LG = 12;
    reg  [7:0] x2_1;
    always @(posedge clk) x2_1 <= xm2[{tm2, c[8:0]}];
    wire [7:0] x2_d;
    dly #(.W(8), .N(LG - 1)) u_x2 (.clk(clk), .d(x2_1), .q(x2_d));
    // c12: offsets | c13: products | mbqm(9) -> a, b at 23
    reg signed [9:0] xo, mo, ggo;
    reg signed [17:0] pxa, pmb;
    always @(posedge clk) begin
        xo  <= $signed(x2_d) + $signed(hdr[14][8:0]);
        mo  <= m_p2 + $signed(hdr[19][8:0]);
        ggo <= g_q + $signed(hdr[15][8:0]);
        pxa <= xo * ggo;
        pmb <= mo * ggo;
    end
    wire signed [7:0] a_q, b_q;
    mbqm #(.AW(18)) u_a (.clk(clk), .a(pxa), .mult(hdr[11][30:0]), .rs(hdr[12][4:0]), .off(hdr[13][8:0]), .o(a_q));
    mbqm #(.AW(18)) u_b (.clk(clk), .a(pmb), .mult(hdr[16][30:0]), .rs(hdr[17][4:0]), .off(hdr[18][8:0]), .o(b_q));
    localparam LAB = LG + 11;
    // table TSB[b] (2), beta table aligned | difference (1) | mbqm(9) -> d at LAB+12
    wire [8:0] c_ab;
    dly #(.W(9), .N(LAB)) u_cab (.clk(clk), .d(c[8:0]), .q(c_ab));
    assign t4_ra = {2'b00, b_q};
    assign t4_rb = {1'b1, c_ab};
    reg signed [31:0] dsum;
    always @(posedge clk) dsum <= $signed(t4_qb) - $signed(t4_qa);
    wire signed [7:0] d_q;
    mbqm #(.AW(30)) u_d (.clk(clk), .a(dsum[29:0]), .mult(hdr[20][30:0]), .rs(hdr[21][4:0]), .off(hdr[22][8:0]), .o(d_q));
    wire [7:0] a_d;
    dly #(.W(8), .N(12)) u_ad (.clk(clk), .d(a_q), .q(a_d));
    assign t3_ra = {1'b0, a_d};
    assign t3_rb = {1'b1, d_q};
    reg signed [31:0] ysum;
    always @(posedge clk) ysum <= $signed(t3_qa) + $signed(t3_qb);
    wire signed [7:0] y_q;
    mbqm #(.AW(30)) u_y (.clk(clk), .a(ysum[29:0]), .mult(hdr[23][30:0]), .rs(hdr[24][4:0]), .off(hdr[25][8:0]), .o(y_q));
    localparam L2 = LAB + 24;
    wire       v2;
    wire [8:0] c2d;
    vpipe #(.N(L2)) u_v2 (.clk(clk), .rst_n(rst_n), .i(iss && act2), .o(v2));
    dly #(.W(9), .N(L2 - LAB)) u_c2 (.clk(clk), .d(c_ab), .q(c2d));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) done2 <= 1'b0;
        else if (ready) done2 <= 1'b0;
        else if (v2 && c2d == cols[8:0] - 9'd1) done2 <= 1'b1;
    end

    // output row buffer (two rows)
    (* ram_style = "block" *) reg [31:0] om [0:255];
    reg  [23:0] y_pk;
    always @(posedge clk) begin
        if (v2) y_pk <= {y_q, y_pk[23:8]};
        if (v2 && c2d[1:0] == 2'd3) om[{out_rows[0], c2d[8:2]}] <= {y_q, y_pk};
    end

    // ------------------------------------------------------------------
    // writer
    // ------------------------------------------------------------------
    reg  [ 1:0] ws;
    reg  [31:0] w_addr;
    reg  [ 7:0] w_j, w_left;
    reg  [ 6:0] w_beats;
    reg  [ 1:0] b_pend;
    reg  [31:0] om_q;
    localparam W_IDLE = 2'd0, W_AW = 2'd1, W_RD = 2'd2, W_W = 2'd3;
    wire        aw_fire = awvalid && awready;
    wire        w_fire  = wvalid && wready;
    wire [ 7:0] w_jn    = w_j + 8'd1;
    wire [ 7:0] om_ra   = {wr_rows[0], w_fire ? w_jn[6:0] : w_j[6:0]};
    always @(posedge clk) om_q <= om[om_ra];
    assign wdata = om_q;
    assign wstrb = 4'b1111;
    wire [10:0] w_to4k = 11'd1024 - {1'b0, w_addr[11:2]};
    wire [ 7:0] w_l1   = (w_left < 8'd64) ? w_left : 8'd64;
    wire [ 7:0] w_len  = ({3'd0, w_l1} > w_to4k) ? w_to4k[7:0] : w_l1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ws <= W_IDLE; w_addr <= 32'd0; w_j <= 8'd0; w_left <= 8'd0; w_beats <= 7'd0; b_pend <= 2'd0;
            wr_rows <= 10'd0; awvalid <= 1'b0; awaddr <= 32'd0; awlen <= 8'd0; wvalid <= 1'b0; wlast <= 1'b0;
            busy <= 1'b0;
        end else if (go) begin
            ws <= W_IDLE; w_addr <= y_addr; w_j <= 8'd0; w_left <= rw; b_pend <= 2'd0; wr_rows <= 10'd0;
            awvalid <= 1'b0; wvalid <= 1'b0;
            busy <= 1'b1;
        end else begin
            b_pend <= b_pend + (aw_fire ? 2'd1 : 2'd0) - (bvalid ? 2'd1 : 2'd0);
            case (ws)
                W_IDLE: if (out_rows != wr_rows && b_pend < 2'd2) begin
                    awvalid <= 1'b1;
                    awaddr  <= w_addr;
                    awlen   <= w_len - 8'd1;
                    w_beats <= w_len[6:0];
                    ws      <= W_AW;
                end
                W_AW: if (awready) begin awvalid <= 1'b0; ws <= W_RD; end
                W_RD: begin
                    wvalid <= 1'b1; wlast <= (w_beats == 7'd1); ws <= W_W;
                end
                W_W: if (wready) begin
                    w_j     <= w_jn;
                    w_addr  <= w_addr + 32'd4;
                    w_left  <= w_left - 8'd1;
                    w_beats <= w_beats - 7'd1;
                    wlast   <= (w_beats == 7'd2);
                    if (w_beats == 7'd1) begin
                        wvalid <= 1'b0;
                        ws     <= W_IDLE;
                        if (w_left == 8'd1) begin
                            w_j <= 8'd0; w_left <= rw; wr_rows <= wr_rows + 10'd1;
                        end
                    end
                end
            endcase
            if (busy && steps_done && wr_rows == rows && ws == W_IDLE && b_pend == 2'd0) busy <= 1'b0;
        end
    end
endmodule

// valid-bit pipeline with reset
module vpipe #(parameter N = 2) (input clk, input rst_n, input i, output o);
    reg [N-1:0] sr;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) sr <= {N{1'b0}}; else sr <= {sr[N-2:0], i};
    assign o = sr[N-1];
endmodule
