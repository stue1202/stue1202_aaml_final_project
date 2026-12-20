`timescale 1ns / 1ps
// -----------------------------------------------------------------------------
// ew_unit : int8 elementwise / row-reduction engine (bit-exact with TFLM)
//
// The op is viewed as an R x D matrix (row-major output). Each operand is
//   mode 0 FULL   : X[r*D + c]
//   mode 1 ROW    : X[r]          (shape [..,R,1])
//   mode 2 COL    : X[c]          (shape [D])
//   mode 3 SCALAR : X[0]
// Ops (y = output int8 unless noted):
//   0 ADD    : y = clamp(MBQM(T1[a] + T2[b], mo, sho) + oo)
//   1 SUB    : y = clamp(MBQM(T1[a] - T2[b], mo, sho) + oo)
//   2 MUL    : y = clamp(MBQM((a+o1)*(b+o2), mo, sho) + oo)
//   3 SQDIFF : y = clamp(MBQM((T1[a]-T2[b])^2, mo, sho) + oo)
//   4 ROWSUM : Y32[r] = sum_c A[r*D + c]            (int32, A must be FULL)
//   5 SM1    : softmax pass 1, A FULL, B -> 256-word table T (TFLM acc table)
//              Y32[2r] = sum_c T[max_r - A[r][c]], Y32[2r+1] = max_r
//   6 SM2    : softmax pass 2, A FULL, B -> [256-word exp table E][R x 2 words
//              {scale_r, max_r << 8 | exponent_r}],
//              y = clamp(MBQM(E[max_r - a], scale_r, -exponent_r) + oo)
// with T1[v] = MBQM((v+o1) << ls, m1, sh1), T2[v] = MBQM((v+o2) << ls, m2, sh2)
// (TFLM's MultiplyByQuantizedMultiplierSmallerThanOneExp for shift <= 0).
// T1/T2 depend on one int8 value only, so they are generated once per run
// with the same requantiser used for the outputs.
//
// Processing is row by row: load the FULL operand rows (raw words, the byte
// offset is applied when reading), stream the D elements through the pipeline
// at one element per cycle, then write the output row with byte strobes.
// Limits: 1 <= D <= 2048, R <= 4095 (ROW operands: R <= 2048, SM2: R <= 1024).
// -----------------------------------------------------------------------------
module ew_unit (
    input             clk,
    input             rst_n,
    input             go,
    output reg        busy,

    input      [31:0] a_addr,
    input      [31:0] b_addr,
    input      [31:0] y_addr,
    input      [11:0] rows,
    input      [11:0] cols,
    input      [ 2:0] op,
    input      [ 1:0] mode_a,
    input      [ 1:0] mode_b,
    input             a_trn,        // A is a preloaded R x D block read transposed
    input      [15:0] y_stride,     // output row stride in bytes (0: cols)
    input      [31:0] o1, o2, ls, m1, sh1, m2, sh2, mo, sho, oo, amin, amax,

    // AXI master (shared port, muxed outside)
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
    output reg [ 3:0] wstrb,
    output reg        wlast,
    input             wready,
    input             bvalid
);
    localparam OP_ADD = 3'd0, OP_SUB = 3'd1, OP_MUL = 3'd2, OP_SQD = 3'd3, OP_SUM = 3'd4,
               OP_SM1 = 3'd5, OP_SM2 = 3'd6;
    localparam M_FULL = 2'd0, M_ROW = 2'd1, M_COL = 2'd2, M_SCL = 2'd3;

    localparam S_IDLE = 5'd0,  S_TBL1 = 5'd1, S_TBL2 = 5'd2, S_TBLW = 5'd3,
               S_PREA = 5'd4,  S_PREB = 5'd5, S_LDA  = 5'd6, S_LDB  = 5'd7,
               S_COMP = 5'd8,  S_CWT  = 5'd9, S_WROW = 5'd10, S_WAW = 5'd11,
               S_WRD  = 5'd12, S_WW   = 5'd13, S_NEXT = 5'd14, S_DONE = 5'd15,
               S_TLD  = 5'd16, S_PLD  = 5'd17, S_PRM  = 5'd18, S_PRM2 = 5'd19,
               S_PRM3 = 5'd20;

    reg [4:0] st;
    wire is_sm = (op == OP_SM1) || (op == OP_SM2);
    reg       tbl_hold2;                // which table the draining phase fills
    wire use_tbl = (op == OP_ADD) || (op == OP_SUB) || (op == OP_SQD);

    // ------------------------------------------------------------------
    // operand buffers (raw words as read; byte offset applied on read)
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [31:0] buf_a [0:1023];
    (* ram_style = "block" *) reg [31:0] buf_b [0:1023];
    reg [1:0] off_a, off_b;                 // byte offset of buffer contents
    (* ram_style = "block" *) reg [31:0] pbuf [0:2047];   // SM2 row parameters
    reg  [10:0] pb_ra;
    reg  [31:0] pb_rd;
    always @(posedge clk) pb_rd <= pbuf[pb_ra];

    // ------------------------------------------------------------------
    // loader : reads ld_len bytes from ld_addr into buf_a / buf_b
    // ------------------------------------------------------------------
    reg [ 1:0] ld_tgt;                      // 0 buf_a, 1 buf_b, 2 table, 3 params
    reg [31:0] ld_rq_addr;                  // next word-aligned request address
    reg [12:0] ld_rq_left, ld_rv_left;      // raw words to request / receive
    reg [11:0] ld_widx;
    reg [ 1:0] ld_out;                      // AR bursts issued, RLAST not received
    wire [10:0] ld_to4k = 11'd1024 - {1'b0, ld_rq_addr[11:2]};
    wire [12:0] ld_bla  = (ld_rq_left < 13'd64) ? ld_rq_left : 13'd64;
    wire [12:0] ld_blen = (ld_bla > {2'd0, ld_to4k}) ? {2'd0, ld_to4k} : ld_bla;
    wire        ld_act  = (st == S_LDA) || (st == S_LDB) || (st == S_TLD) || (st == S_PLD);
    wire        ld_beat = ld_act && rvalid;
    wire        ld_done = ld_act && (ld_rv_left == 13'd0) && !arvalid;

    always @(posedge clk) begin
        if (ld_beat && ld_tgt == 2'd0) buf_a[ld_widx[9:0]] <= rdata;
        if (ld_beat && ld_tgt == 2'd1) buf_b[ld_widx[9:0]] <= rdata;
        if (ld_beat && ld_tgt == 2'd3) pbuf[ld_widx[10:0]] <= rdata;
    end

    // ------------------------------------------------------------------
    // row state
    // ------------------------------------------------------------------
    reg [11:0] r;
    reg [31:0] ra_addr, rb_addr, ry_addr;    // current row addresses (FULL)
    reg [ 1:0] off_y;
    wire a_full = (mode_a == M_FULL) && !a_trn;
    // transposed A: the whole block (D source rows of R bytes) is preloaded and
    // element (r, c) is byte c*R + r of it (R*D + 3 <= 4096)
    wire [13:0] trn_len = rows * cols;
    wire b_full = (mode_b == M_FULL) && (op <= OP_SQD);

    function [11:0] vec_len(input [1:0] md);
        case (md)
            M_ROW:   vec_len = rows;
            M_COL:   vec_len = cols;
            default: vec_len = 12'd1;
        endcase
    endfunction

    // ------------------------------------------------------------------
    // compute pipeline
    // ------------------------------------------------------------------
    reg  [11:0] c;                          // issue counter
    reg  [11:0] n_out;                      // outputs written this phase
    reg  [ 8:0] t_i;                        // table generation counter
    wire        issue = (st == S_COMP) && (c != cols);

    // s0 -> BRAM read
    reg  [11:0] ia_acc;                     // transposed-A index of the next issue
    wire [11:0] ia_tr = (c == 12'd0) ? r : ia_acc;
    wire [11:0] ia = a_trn ? ia_tr :
                     (mode_a == M_FULL || mode_a == M_COL) ? c : (mode_a == M_ROW) ? r : 12'd0;
    always @(posedge clk) if (issue) ia_acc <= ia_tr + rows;
    wire [11:0] ib = (mode_b == M_FULL || mode_b == M_COL) ? c : (mode_b == M_ROW) ? r : 12'd0;
    wire [12:0] qa = {1'b0, ia} + {11'd0, off_a};
    wire [12:0] qb = {1'b0, ib} + {11'd0, off_b};
    reg  [31:0] wa1, wb1;
    reg  [ 1:0] la1, lb1;
    reg         v1, v2, v3, v4, v5;
    reg  [11:0] c1, c2, c3, c4, c5;
    always @(posedge clk) begin
        wa1 <= buf_a[qa[11:2]];
        wb1 <= buf_b[qb[11:2]];
        la1 <= qa[1:0];
        lb1 <= qb[1:0];
        c1  <= c;
    end

    function [7:0] lane(input [31:0] w, input [1:0] l);
        case (l)
            2'd0:    lane = w[ 7: 0];
            2'd1:    lane = w[15: 8];
            2'd2:    lane = w[23:16];
            default: lane = w[31:24];
        endcase
    endfunction

    // s1 : byte select
    reg [7:0] x2, y2;
    always @(posedge clk) begin
        x2 <= lane(wa1, la1);
        y2 <= lane(wb1, lb1);
        c2 <= c1;
    end

    // input tables (distributed RAM, async read)
    (* ram_style = "distributed" *) reg [31:0] tbl1 [0:255];
    (* ram_style = "distributed" *) reg [31:0] tbl2 [0:255];
    // softmax state
    reg  signed [7:0]  smax;                 // SM1: running row max
    reg  signed [31:0] ssum;                 // SM1: sum of table entries
    reg                pass_b;               // SM1: second pass over the row
    reg  [31:0]        row_scale;            // SM2 row parameters
    reg  [ 7:0]        row_exp;
    reg  signed [7:0]  row_max;
    wire [ 7:0] d_sm1 = smax - x2;           // 0..255 (max - x)
    wire [ 7:0] d_sm2 = row_max - x2;
    wire [31:0] t1v = tbl1[(op == OP_SM1) ? d_sm1 : (x2 ^ 8'h80)];
    wire [31:0] t2v = tbl2[(op == OP_SM2) ? d_sm2 : (y2 ^ 8'h80)];

    // s2 : table lookup / offsets
    reg signed [31:0] sv3, mx3, my3;
    always @(posedge clk) begin
        sv3 <= (op == OP_ADD) ? ($signed(t1v) + $signed(t2v)) :
               (op == OP_SM2) ? $signed(t2v) : ($signed(t1v) - $signed(t2v));
        mx3 <= $signed({{24{x2[7]}}, x2}) + $signed(o1);
        my3 <= $signed({{24{y2[7]}}, y2}) + $signed(o2);
        c3  <= c2;
    end

    // s3/s4 : multiply (square for SQDIFF, (a+o1)(b+o2) for MUL)
    wire signed [31:0] mul_a = (op == OP_MUL) ? mx3 : sv3;
    wire signed [31:0] mul_b = (op == OP_MUL) ? my3 : sv3;
    reg signed [31:0] p4, p5, sv4, sv5;
    always @(posedge clk) begin
        p4  <= mul_a * mul_b;
        sv4 <= sv3;
        c4  <= c3;
        p5  <= p4;
        sv5 <= sv4;
        c5  <= c4;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0; v5 <= 1'b0;
        end else begin
            v1 <= issue; v2 <= v1; v3 <= v2; v4 <= v3; v5 <= v4;
        end
    end

    // row sum (ROWSUM op) at s2
    reg signed [31:0] rsum;
    always @(posedge clk) begin
        if (st == S_PREA || st == S_LDA) rsum <= 32'sd0;
        else if (v2 && op == OP_SUM) rsum <= rsum + $signed({{24{x2[7]}}, x2});
    end
    always @(posedge clk) begin
        if (st == S_LDA) begin
            smax <= -8'sd128;
            ssum <= 32'sd0;
        end else if (v2 && op == OP_SM1) begin
            if (!pass_b) smax <= ($signed(x2) > smax) ? $signed(x2) : smax;
            else         ssum <= ssum + $signed(t1v);
        end
    end

    // ------------------------------------------------------------------
    // requantiser : table generation and outputs
    // ------------------------------------------------------------------
    wire        tbl_phase2 = (st == S_TBL2);
    wire        tbl_issue  = ((st == S_TBL1) || (st == S_TBL2)) && !t_i[8];
    wire signed [31:0] tv  = $signed({24'd0, t_i[7:0]}) - 32'sd128 +
                             $signed(tbl_phase2 ? o2 : o1);
    wire        [31:0] tx  = tv << ls[4:0];
    wire [31:0] rq_mult  = (st == S_TBL1) ? m1  : (st == S_TBL2) ? m2  :
                           (st == S_TBLW) ? (tbl_hold2 ? m2 : m1) :
                           (op == OP_SM2) ? row_scale : mo;
    wire [31:0] rq_shift = (st == S_TBL1) ? sh1 : (st == S_TBL2) ? sh2 :
                           (st == S_TBLW) ? (tbl_hold2 ? sh2 : sh1) :
                           (op == OP_SM2) ? (32'd0 - {24'd0, row_exp}) : sho;

    wire        rq_in_v   = tbl_issue || (v5 && op != OP_SUM && op != OP_SM1);
    wire [31:0] rq_in_acc = tbl_issue ? tx :
                            ((op == OP_ADD || op == OP_SUB || op == OP_SM2) ? sv5 : p5);
    // tag = {is_table, table2, index[11:0]}
    wire [13:0] rq_in_tag = tbl_issue ? {1'b1, tbl_phase2, 4'd0, t_i[7:0]} : {2'b00, c5};
    wire        rq_v;
    wire [ 7:0] rq_q;
    wire [13:0] rq_tag;
    wire [31:0] rq_raw;

    fc_requant #(.TAGW(14)) u_rq (
        .clk    (clk),
        .rst_n  (rst_n),
        .i_v    (rq_in_v),
        .i_acc  (rq_in_acc),
        .i_cc   (32'd0),
        .i_tag  (rq_in_tag),
        .mult   (rq_mult),
        .shift  (rq_shift),
        .out_off(oo),
        .act_min(amin),
        .act_max(amax),
        .o_v    (rq_v),
        .o_q    (rq_q),
        .o_tag  (rq_tag),
        .o_raw  (rq_raw)
    );

    // single write port per table (required for distributed RAM inference):
    // requantiser-generated tables (ADD/SUB/SQD) or memory-loaded softmax tables
    wire        tw_ld  = ld_beat && ld_tgt == 2'd2;
    wire        tw1_en = tw_ld ? (op == OP_SM1) : (rq_v && rq_tag[13] && !rq_tag[12]);
    wire        tw2_en = tw_ld ? (op == OP_SM2) : (rq_v && rq_tag[13] &&  rq_tag[12]);
    wire [7:0]  tw_a   = tw_ld ? ld_widx[7:0] : rq_tag[7:0];
    wire [31:0] tw_d   = tw_ld ? rdata : rq_raw;
    always @(posedge clk) begin
        if (tw1_en) tbl1[tw_a] <= tw_d;
        if (tw2_en) tbl2[tw_a] <= tw_d;
    end

    // output row buffer (bytes pre-rotated by the row's destination offset)
    (* ram_style = "block" *) reg [31:0] obuf [0:1023];
    wire        o_wr  = rq_v && !rq_tag[13];
    wire [12:0] o_pos = {1'b0, rq_tag[11:0]} + {11'd0, off_y};
    wire [ 3:0] o_we  = o_wr ? (4'b0001 << o_pos[1:0]) : 4'b0000;
    reg  [ 9:0] ob_ra;
    reg  [31:0] ob_rd;
    integer bi;
    always @(posedge clk) begin
        for (bi = 0; bi < 4; bi = bi + 1)
            if (o_we[bi]) obuf[o_pos[11:2]][bi*8 +: 8] <= rq_q;
        ob_rd <= obuf[ob_ra];
    end

    // ------------------------------------------------------------------
    // writer state
    // ------------------------------------------------------------------
    reg [31:0] wr_addr;
    reg [ 9:0] wr_j, row_words, row_left;
    reg [ 6:0] beat_left;
    reg [ 7:0] b_pend;
    wire [10:0] wr_to4k = 11'd1024 - {1'b0, wr_addr[11:2]};
    wire [10:0] wr_bla  = (row_left < 10'd64) ? {1'b0, row_left} : 11'd64;
    wire [10:0] wr_blen = (wr_bla > wr_to4k) ? wr_to4k : wr_bla;
    wire [13:0] rw_sum  = {12'd0, off_y} + {2'd0, cols} + 14'd3;
    wire [ 1:0] row_e   = off_y + cols[1:0];
    wire [ 3:0] strb_f  = (wr_j == 10'd0) ? (4'b1111 << off_y) : 4'b1111;
    wire [ 3:0] strb_l  = (wr_j != row_words - 10'd1) ? 4'b1111 :
                          (row_e == 2'd0) ? 4'b1111 : ((4'b0001 << row_e) - 4'b0001);
    // strobe of the following beat (never the first word of the row)
    wire [ 9:0] wj_n    = wr_j + 10'd1;
    wire [ 3:0] strb_n  = (wj_n != row_words - 10'd1) ? 4'b1111 :
                          (row_e == 2'd0) ? 4'b1111 : ((4'b0001 << row_e) - 4'b0001);
    wire        aw_fire = awvalid && awready;
    wire        w_fire  = (st == S_WW) && wready;

    // one beat per cycle: on a W handshake the next word is fetched, so ob_rd
    // holds obuf[wr_j] whenever wvalid is high
    always @(*) ob_ra = w_fire ? wj_n : wr_j;
    assign wdata = (op == OP_SUM) ? rsum :
                   (op == OP_SM1) ? ((wr_j == 10'd0) ? ssum : {{24{smax[7]}}, smax}) : ob_rd;

    // ------------------------------------------------------------------
    // main FSM
    // ------------------------------------------------------------------
    // raw 32-bit words covering len bytes that start at byte offset o
    function [12:0] raw_words(input [1:0] o, input [13:0] len);
        reg [15:0] t;
        begin
            t = {14'd0, o} + {2'd0, len} + 16'd3;
            raw_words = t[14:2];
        end
    endfunction

    task start_load(input [1:0] tgt, input [31:0] addr, input [13:0] len);
        begin
            ld_tgt     <= tgt;
            ld_rq_addr <= {addr[31:2], 2'b00};
            ld_rq_left <= raw_words(addr[1:0], len);
            ld_rv_left <= raw_words(addr[1:0], len);
            ld_widx    <= 12'd0;
            if (tgt == 2'd1) off_b <= addr[1:0];
            if (tgt == 2'd0) off_a <= addr[1:0];
        end
    endtask

    // choose what follows the per-row operand loads
    task goto_row_start;
        begin
            if (a_full) begin
                start_load(2'd0, ra_addr, {2'd0, cols});
                st <= S_LDA;
            end else if (b_full) begin
                start_load(2'd1, rb_addr, {2'd0, cols});
                st <= S_LDB;
            end else begin
                c <= 12'd0; n_out <= 12'd0;
                st <= S_COMP;
            end
        end
    endtask

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; busy <= 1'b0;
            arvalid <= 1'b0; araddr <= 32'd0; arlen <= 8'd0;
            awvalid <= 1'b0; awaddr <= 32'd0; awlen <= 8'd0;
            wvalid <= 1'b0; wstrb <= 4'b1111; wlast <= 1'b0;
            ld_tgt <= 2'd0; ld_rq_addr <= 32'd0; ld_rq_left <= 13'd0; ld_rv_left <= 13'd0;
            ld_widx <= 12'd0; ld_out <= 2'd0; off_a <= 2'd0; off_b <= 2'd0;
            pass_b <= 1'b0; pb_ra <= 11'd0; row_scale <= 32'd0; row_exp <= 8'd0; row_max <= 8'sd0;
            r <= 12'd0; ra_addr <= 32'd0; rb_addr <= 32'd0; ry_addr <= 32'd0; off_y <= 2'd0;
            c <= 12'd0; n_out <= 12'd0; t_i <= 9'd0; tbl_hold2 <= 1'b0;
            wr_addr <= 32'd0; wr_j <= 10'd0; row_words <= 10'd0; row_left <= 10'd0;
            beat_left <= 7'd0; b_pend <= 8'd0;
        end else begin
            b_pend <= b_pend + (aw_fire ? 8'd1 : 8'd0) - (bvalid ? 8'd1 : 8'd0);
            if (o_wr && (st == S_COMP || st == S_CWT)) n_out <= n_out + 12'd1;

            // ---------------- loader (active in S_PRE*/S_LD*) ----------------
            if (arvalid && arready) arvalid <= 1'b0;
            // at most 2 outstanding reads / writes (SmartConnect port limit)
            ld_out <= ld_out + ((ld_act && !arvalid && ld_rq_left != 13'd0 && ld_out < 2'd2) ? 2'd1 : 2'd0)
                             - ((ld_beat && rlast) ? 2'd1 : 2'd0);
            if (ld_act && !arvalid && ld_rq_left != 13'd0 && ld_out < 2'd2) begin
                arvalid    <= 1'b1;
                araddr     <= ld_rq_addr;
                arlen      <= ld_blen[7:0] - 8'd1;
                ld_rq_addr <= ld_rq_addr + {17'd0, ld_blen, 2'b00};
                ld_rq_left <= ld_rq_left - ld_blen;
            end
            if (ld_beat) begin
                ld_widx    <= ld_widx + 12'd1;
                ld_rv_left <= ld_rv_left - 13'd1;
            end

            case (st)
                S_IDLE: if (go) begin
                    busy    <= 1'b1;
                    r       <= 12'd0;
                    ra_addr <= a_addr;
                    rb_addr <= b_addr;
                    ry_addr <= y_addr;
                    t_i     <= 9'd0;
                    if (is_sm) begin
                        start_load(2'd2, b_addr, 14'd1024);   // 256-word table
                        st <= S_TLD;
                    end else begin
                        st <= use_tbl ? S_TBL1 : S_PREA;
                    end
                end
                S_TLD: if (ld_done) begin
                    if (op == OP_SM2) begin
                        start_load(2'd3, b_addr + 32'd1024, {rows[10:0], 3'b000});
                        st <= S_PLD;
                    end else begin
                        r <= 12'd0;
                        start_load(2'd0, ra_addr, {2'd0, cols});
                        st <= S_LDA;
                    end
                end
                S_PLD: if (ld_done) begin
                    r <= 12'd0;
                    start_load(2'd0, ra_addr, {2'd0, cols});
                    st <= S_LDA;
                end
                S_PRM: begin                    // fetch {scale, max|exp} of row r
                    pb_ra <= {r[9:0], 1'b1};
                    st    <= S_PRM2;
                end
                S_PRM2: begin
                    row_scale <= pb_rd;         // pbuf[2r]
                    st        <= S_PRM3;
                end
                S_PRM3: begin
                    row_exp <= pb_rd[7:0];      // pbuf[2r+1]
                    row_max <= pb_rd[15:8];
                    c <= 12'd0; n_out <= 12'd0;
                    st <= S_COMP;
                end
                S_TBL1: begin
                    t_i <= t_i + 9'd1;
                    if (t_i[8]) begin           // 256 issued: drain phase 1
                        tbl_hold2 <= 1'b0;
                        n_out     <= 12'd0;
                        st        <= S_TBLW;
                    end
                end
                S_TBLW: begin
                    // wait for the requantiser pipeline to empty (16 cycles)
                    n_out <= n_out + 12'd1;
                    if (n_out == 12'd16) begin
                        t_i <= 9'd0;
                        if (!tbl_hold2) begin
                            tbl_hold2 <= 1'b1;
                            st        <= S_TBL2;
                        end else begin
                            st <= S_PREA;
                        end
                    end
                end
                S_TBL2: begin
                    t_i <= t_i + 9'd1;
                    if (t_i[8]) begin
                        n_out <= 12'd0;
                        st    <= S_TBLW;
                    end
                end
                S_PREA: begin
                    // vector operands are loaded once per run
                    if (!a_full) begin
                        start_load(2'd0, a_addr, a_trn ? trn_len : {2'd0, vec_len(mode_a)});
                        st <= S_LDA;            // reuse LDA, flagged by r == 4095
                        r  <= 12'hFFF;
                    end else begin
                        st <= S_PREB;
                    end
                end
                S_PREB: begin
                    if (!b_full && op != OP_SUM) begin
                        start_load(2'd1, b_addr, {2'd0, vec_len(mode_b)});
                        st <= S_LDB;
                        r  <= 12'hFFE;
                    end else begin
                        r <= 12'd0;
                        goto_row_start;
                    end
                end
                S_LDA: if (ld_done) begin
                    pass_b <= 1'b0;
                    if (r == 12'hFFF) begin     // finished the A vector preload
                        st <= S_PREB;
                    end else if (op == OP_SM2) begin
                        pb_ra <= {r[9:0], 1'b0};
                        st    <= S_PRM;
                    end else if (b_full) begin
                        start_load(2'd1, rb_addr, {2'd0, cols});
                        st <= S_LDB;
                    end else begin
                        c <= 12'd0; n_out <= 12'd0;
                        st <= S_COMP;
                    end
                end
                S_LDB: if (ld_done) begin
                    if (r == 12'hFFE) begin     // finished the B vector preload
                        r <= 12'd0;
                        goto_row_start;
                    end else begin
                        c <= 12'd0; n_out <= 12'd0;
                        st <= S_COMP;
                    end
                end
                S_COMP: begin
                    off_y <= ry_addr[1:0];
                    if (issue) c <= c + 12'd1;
                    else       st <= S_CWT;
                end
                S_CWT: begin
                    // wait until every output of this row has been produced
                    if (op == OP_SUM) begin
                        if (!v1 && !v2 && !v3) begin
                            wr_addr  <= y_addr + {18'd0, r, 2'b00};
                            row_words <= 10'd1;
                            row_left  <= 10'd1;
                            wr_j      <= 10'd0;
                            st        <= S_WAW;
                        end
                    end else if (op == OP_SM1) begin
                        if (!v1 && !v2 && !v3) begin
                            if (!pass_b) begin  // max known: second pass sums the table
                                pass_b <= 1'b1;
                                c      <= 12'd0;
                                st     <= S_COMP;
                            end else begin      // write {sum, max}
                                wr_addr   <= y_addr + {17'd0, r, 3'b000};
                                row_words <= 10'd2;
                                row_left  <= 10'd2;
                                wr_j      <= 10'd0;
                                st        <= S_WAW;
                            end
                        end
                    end else begin
                        if (n_out == cols) begin
                            wr_addr   <= {ry_addr[31:2], 2'b00};
                            row_words <= rw_sum[11:2];
                            row_left  <= rw_sum[11:2];
                            wr_j      <= 10'd0;
                            st        <= S_WAW;
                        end
                    end
                end
                S_WAW: begin
                    if (!awvalid && b_pend < 8'd2) begin
                        awvalid   <= 1'b1;
                        awaddr    <= wr_addr;
                        awlen     <= wr_blen[7:0] - 8'd1;
                        beat_left <= wr_blen[6:0];
                    end else if (aw_fire) begin
                        awvalid <= 1'b0;
                        st      <= S_WRD;
                    end
                end
                S_WRD: begin
                    wvalid <= 1'b1;
                    wlast  <= (beat_left == 7'd1);
                    wstrb  <= (op == OP_SUM || op == OP_SM1) ? 4'b1111 : (strb_f & strb_l);
                    st <= S_WW;
                end
                S_WW: begin
                    if (wready) begin
                        wr_j      <= wj_n;
                        wr_addr   <= wr_addr + 32'd4;
                        row_left  <= row_left - 10'd1;
                        beat_left <= beat_left - 7'd1;
                        if (beat_left == 7'd1) begin
                            wvalid <= 1'b0;
                            st     <= (row_left == 10'd1) ? S_NEXT : S_WAW;
                        end else begin
                            wlast <= (beat_left == 7'd2);
                            wstrb <= (op == OP_SUM || op == OP_SM1) ? 4'b1111 : strb_n;
                        end
                    end
                end
                S_NEXT: begin
                    if (r == rows - 12'd1) begin
                        st <= S_DONE;
                    end else begin
                        r       <= r + 12'd1;
                        ra_addr <= ra_addr + {20'd0, cols};
                        rb_addr <= rb_addr + {20'd0, cols};
                        ry_addr <= ry_addr + ((y_stride != 16'd0) ? {16'd0, y_stride} : {20'd0, cols});
                        // next row's loads (mirrors goto_row_start with +cols)
                        if (a_full) begin
                            start_load(2'd0, ra_addr + {20'd0, cols}, {2'd0, cols});
                            st <= S_LDA;
                        end else if (b_full) begin
                            start_load(2'd1, rb_addr + {20'd0, cols}, {2'd0, cols});
                            st <= S_LDB;
                        end else begin
                            c <= 12'd0; n_out <= 12'd0;
                            st <= S_COMP;
                        end
                    end
                end
                S_DONE: begin
                    if (b_pend == 8'd0 && !aw_fire) begin
                        busy <= 1'b0;
                        st   <= S_IDLE;
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
