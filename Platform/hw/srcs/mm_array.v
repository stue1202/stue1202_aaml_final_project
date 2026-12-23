`timescale 1ns / 1ps
// -----------------------------------------------------------------------------
// mm_array : int8 matrix-multiply engine (see NPU.v for the operation)
//
//   * 128-PE 1-D systolic array, 4 weight columns per pass, 4 bytes of W per
//     slot. The issue / array / drain part advances once per slot = two clk
//     cycles (clock enable `en`); AXI, buffers and requantisers run every clk
//   * W stream -> FIFO -> ping-pong column buffers -> packed words -> PE 0
//   * two drain chains -> two bit-exact requantisers -> double-buffered
//     64-column output tile -> AXI write engine (one beat per clk)
//
//
// Zero-column skipping (exact). A run with c_rec records, for every output
// column, whether any of the M values differs from the output zero point. The
// next run with c_skip takes that output as X: columns that are zero in all M
// rows contribute nothing to any sum, so their bytes are removed from the X and
// W streams on arrival (byte compactor) and the array only sees the live
// columns. Needs w_off = 0, equal M, and N of the recording run = K.
//
// Such a run avoids two transfers:
//   * X: while the recording run (K <= 512) writes its result to memory, the
//     live bytes also go to the free part of the PE banks (words 128..511) in
//     compacted form. X is taken from there if it fits (tap / xtap below).
//   * W (c_gat): c_wg points to a second copy of W, stored as blocks of 32 output
//     columns, W'[n / 32][k][n % 32], one block every 64 KB (2048 x 32 bytes),
//     4 KB aligned, N % 32 == 0. With at most 1024 live columns the engine reads
//     only the 32-byte groups of the live k (gat below).
// In every other case X and the regular W are read, with the same result.
//
// Single-row runs (M = 1) do not use the array: every weight word goes straight
// to a 4-MAC dot-product unit, one word per clk.
//
// X, W, B, Y and the output strides must be 4-byte aligned and K % 4 == 0.
// -----------------------------------------------------------------------------
module mm_array (
    input             clk,
    input             rst_n,
    input             run_go,           // one-cycle start pulse
    input             running,
    output            finish,

    // configuration (static during a run)
    input      [31:0] c_x, c_w, c_b, c_y,
    input      [ 7:0] c_m,
    input      [11:0] c_k, c_n,
    input      [31:0] c_inoff, c_outoff, c_mult, c_shift, c_amin, c_amax, c_woff,
    input             c_hasb, c_keepx, c_trn, c_rec, c_skip, c_gat,
    input      [31:0] c_wg,
    input      [15:0] c_rstr, c_tstr,

    // AXI (already qualified with ownership of the port)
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
    localparam NPE = 128, AW = 28;

    reg v1;                                              // single-row run
    reg gat;                                             // W comes from c_wg, live columns only
    reg xtap;                                            // X is already in the PE banks
    always @(posedge clk) v1 <= (c_m == 8'd1) && !c_trn && !gat;

    // slot enable: high in the second clk cycle of a slot
    reg en = 1'b0;
    always @(posedge clk) en <= ~en;

    // ------------------------------------------------------------------
    // derived configuration (several instructions separate CFG from START)
    // ------------------------------------------------------------------
    wire [ 9:0] kr = c_k[11:2];                          // words per column / X row in memory
    reg  [11:0] live_n;                                  // live columns of the recorded run
    reg  [ 9:0] kw;                                      // words per column / X row in the array
    wire [11:0] ke = {kw, 2'b00};
    always @(posedge clk) kw <= !c_skip ? kr : (live_n == 12'd0) ? 10'd1 : live_n[11:2] + {9'd0, live_n[1:0] != 2'd0};
    wire        live_none = (live_n == 12'd0);
    wire        live_1k   = (live_n <= 12'd1024);
    reg         tp_en;                                   // this run also stores its result in the PE banks
    reg         tp_val;                                  // the banks hold the result of the last run
    always @(posedge clk) begin
        tp_en <= c_rec && !c_trn && (kr <= 10'd128);
        gat   <= c_gat && c_skip && live_1k;
        if (!rst_n)      tp_val <= 1'b0;
        else if (run_go) tp_val <= tp_en;
        // `running` rises together with run_go, so xtap is constant during a run
        if (!running)    xtap <= c_skip && c_gat && tp_val && (live_n <= 12'd1532) && (c_m != 8'd1 || live_1k);
    end
    reg  [20:0] xw_r, ww_r;                              // words of X / W
    reg  [ 5:0] nblocks_r;
    reg  [ 8:0] gap_r;                                   // idle cycles between passes
    reg  [31:0] kconst_r;                                // K * in_off * w_off
    reg  signed [19:0] kio_r;
    wire signed [ 9:0] inoff = c_inoff[9:0];
    wire signed [ 9:0] woff  = c_woff[9:0];
    always @(posedge clk) begin
        xw_r      <= c_m * kr;
        ww_r      <= c_n[11:0] * kr;
        nblocks_r <= c_n[11:6] + {5'd0, (c_n[5:0] != 6'd0)};
        gap_r     <= ({3'd0, c_m, 1'b0} > ke) ? ({c_m, 1'b0} - ke[8:0]) : 9'd0;
        kio_r     <= inoff * woff;
        kconst_r  <= $signed(kio_r) * $signed({1'b0, ke});
    end

    // ------------------------------------------------------------------
    // AXI read engine: B (N words), X (M*K/4), W (N*K/4), in this order
    // ------------------------------------------------------------------
    localparam RG_B = 2'd0, RG_X = 2'd1, RG_W = 2'd2, RG_DONE = 2'd3;
    localparam WF_DEPTH = 256;
    reg  [ 1:0] rq_rg, rv_rg;
    reg  [31:0] rq_addr;
    reg  [20:0] rq_left, rv_left;
    reg  [ 9:0] w_inflight;
    reg  [ 1:0] ar_out;
    reg  [ 8:0] wf_count;

    wire [10:0] to4k_r = 11'd1024 - {1'b0, rq_addr[11:2]};
    wire [ 6:0] bl_a   = (rq_left < 21'd64) ? rq_left[6:0] : 7'd64;
    wire [ 6:0] blen   = ({4'd0, bl_a} > to4k_r) ? to4k_r[6:0] : bl_a;
    wire        rq_ok  = (rq_rg != RG_W) ||
                         ({1'b0, wf_count} + w_inflight + {3'd0, blen} <= WF_DEPTH - 8);
    wire        rq_gw  = gat && (rq_rg == RG_W);         // bursts come from the live-column scan
    reg         gd_v, gd_lb, gd_la;                      // next burst: valid, last of block / of run
    reg  [31:0] gd_addr;
    reg  [10:0] gd_s;                                    // first column
    reg  [ 3:0] gd_n;                                    // number of columns (8 words each)
    wire        rq_issue = running && !run_go && !arvalid && (rq_rg != RG_DONE) &&
                           (rq_gw ? gd_v : rq_ok) && (ar_out < 2'd2);
    wire        gd_take  = rq_issue && rq_gw;
    wire [ 1:0] rg1 = (c_keepx || xtap) ? RG_W : RG_X;   // region after B
    wire [ 1:0] rg0 = c_hasb ? RG_B : rg1;

    function [20:0] rg_words(input [1:0] g);
        rg_words = (g == RG_B) ? {9'd0, c_n} : (g == RG_X) ? xw_r : ww_r;
    endfunction
    function [31:0] rg_addr(input [1:0] g);
        rg_addr = (g == RG_B) ? c_b : (g == RG_X) ? c_x : c_w;
    endfunction
    function [1:0] rg_next(input [1:0] g);
        rg_next = (g == RG_B) ? rg1 : (g == RG_X) ? RG_W : RG_DONE;
    endfunction
    wire [1:0] rq_nx = rg_next(rq_rg), rv_nx = rg_next(rv_rg);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rq_rg <= RG_DONE; rv_rg <= RG_DONE; arvalid <= 1'b0;
            rq_addr <= 32'd0; rq_left <= 21'd0; rv_left <= 21'd0;
            araddr <= 32'd0; arlen <= 8'd0; w_inflight <= 10'd0; ar_out <= 2'd0;
        end else if (run_go) begin
            rq_rg <= rg0; rq_addr <= {rg_addr(rg0) >> 2, 2'b00}; rq_left <= rg_words(rg0);
            rv_rg <= rg0; rv_left <= rg_words(rg0);
            arvalid <= 1'b0; w_inflight <= 10'd0; ar_out <= 2'd0;
        end else begin
            if (arvalid && arready) arvalid <= 1'b0;
            if (rq_issue) begin
                arvalid <= 1'b1;
                araddr  <= rq_gw ? gd_addr : rq_addr;
                arlen   <= (rq_gw ? {1'b0, gd_n, 3'd0} : {1'b0, blen}) - 8'd1;
                if (rq_gw) begin
                    if (gd_la) rq_rg <= RG_DONE;
                end else if (rq_left == {14'd0, blen}) begin
                    rq_rg   <= rq_nx;
                    rq_addr <= {rg_addr(rq_nx) >> 2, 2'b00};
                    rq_left <= rg_words(rq_nx);
                end else begin
                    rq_addr <= rq_addr + {23'd0, blen, 2'b00};
                    rq_left <= rq_left - {14'd0, blen};
                end
            end
            ar_out     <= ar_out + {1'b0, rq_issue} - {1'b0, rvalid && rlast};
            w_inflight <= w_inflight + ((rq_issue && rq_rg == RG_W && !gat) ? {3'd0, blen} : 10'd0)
                                     - {9'd0, rvalid && rv_rg == RG_W && !gat};
            if (rvalid) begin
                if (rv_left == 21'd1) begin
                    rv_rg   <= rv_nx;
                    rv_left <= rg_words(rv_nx);
                end else begin
                    rv_left <= rv_left - 21'd1;
                end
            end
        end
    end

    // registered read data and the live mask of its 4 columns
    reg         eb, rx, rw, r_l;
    reg  [31:0] rd;
    reg  [ 8:0] r_j;                                     // word index within an X / W row
    wire        r_jl = ({1'b0, r_j} == kr - 10'd1);
    (* ram_style = "block" *) reg [3:0] live_mem [0:511];
    reg  [ 3:0] live_q;
    reg         live_f;                                  // nothing is live: keep one column
    wire [ 3:0] r_m = c_skip ? (live_q | {3'd0, live_f}) : 4'b1111;
    always @(posedge clk) begin
        rd     <= rdata;
        eb     <= rvalid && rv_rg == RG_B && rst_n && !run_go;
        rx     <= rvalid && rv_rg == RG_X && rst_n && !run_go;
        rw     <= rvalid && rv_rg == RG_W && !gat && rst_n && !run_go;
        r_l    <= r_jl;
        live_q <= live_mem[r_j];
        live_f <= (live_n == 12'd0) && (r_j == 9'd0);
        if (run_go || !rst_n)                r_j <= 9'd0;
        else if (rvalid && rv_rg != RG_B)    r_j <= r_jl ? 9'd0 : r_j + 9'd1;
    end

    // ---------------- live-column scan (gat): bursts over the live columns ----------------
    // Second copy of the live mask with two asynchronous read ports: A scan / tap, B receive
    (* ram_style = "distributed" *) reg [3:0] live_d [0:511];
    reg  [ 8:0] tm_a;                                    // tap: columns of the word on the W channel
    reg         gs_act, gs_fin, gs_open;
    reg  [11:0] gs_k;                                    // next column to look at
    reg  [10:0] gs_s;                                    // open burst: first column
    reg  [11:0] gs_e;                                    //             last column + 1
    reg  [ 5:0] gs_b;                                    // block of 32 output columns
    reg  [ 1:0] bk_busy;                                 // column-buffer bank is allocated
    wire        cb_rel;
    reg         is_b;
    wire [ 3:0] lda_q  = live_d[tp_en ? tm_a : gs_k[10:2]];
    wire [ 3:0] gs_m   = lda_q | {3'd0, live_none && (gs_k[10:2] == 9'd0)};
    wire        gs_end = (gs_k[11:2] == kr);
    wire        gs_lv  = gs_m[gs_k[1:0]] && !gs_end;
    // extend the open burst: at most 1 dead column in between, 64 beats, same 4 KB page
    wire        gs_ext = (gs_k <= gs_e + 12'd1) && (gs_k - {1'b0, gs_s} < 12'd8) && (gs_k[10:7] == gs_s[10:7]);
    wire        gs_push = gs_act && gs_open && (gs_end || (gs_lv && !gs_ext));
    wire        gs_stall = gs_push && gd_v && !gd_take;
    wire        gs_lblk  = (gs_b == c_n[10:5] - 6'd1);
    always @(posedge clk) begin
        if (!rst_n || run_go) begin
            gs_act <= 1'b0; gs_fin <= !(rst_n && gat); gs_open <= 1'b0; gs_b <= 6'd0; gs_k <= 12'd0;
            bk_busy <= 2'b00; gd_v <= 1'b0;
        end else begin
            if (gd_take) gd_v <= 1'b0;
            if (gs_push && !gs_stall) begin
                gd_v    <= 1'b1;
                gd_addr <= c_wg + {10'd0, gs_b, gs_s, 5'd0};
                gd_s    <= gs_s;
                gd_n    <= gs_e[3:0] - gs_s[3:0];
                gd_lb   <= gs_end;
                gd_la   <= gs_end && gs_lblk;
            end
            if (cb_rel) bk_busy[is_b] <= 1'b0;
            if (!gs_act) begin
                if (!gs_fin && !bk_busy[gs_b[0]]) begin
                    gs_act <= 1'b1; gs_open <= 1'b0; gs_k <= 12'd0;
                    bk_busy[gs_b[0]] <= 1'b1;
                end
            end else if (!gs_stall) begin
                if (gs_end) begin
                    gs_act <= 1'b0; gs_open <= 1'b0; gs_b <= gs_b + 6'd1;
                    if (gs_lblk) gs_fin <= 1'b1;
                end else begin
                    gs_k <= gs_k + ((gs_k[1:0] == 2'd0 && gs_m == 4'd0) ? 12'd4 : 12'd1);
                    if (gs_lv) begin
                        gs_open <= 1'b1;
                        gs_e    <= gs_k + 12'd1;
                        if (!gs_open || !gs_ext) gs_s <= gs_k[10:0];
                    end
                end
            end
        end
    end

    // ---------------- receive (gat): bytes of the live columns -> column buffers ----------------
    reg  [15:0] gq [0:3];                                // bursts under way: {last of block, n, first column}
    reg  [ 1:0] gq_wp, gq_rp;
    reg  [ 2:0] gr_w, gr_i;                              // word within a column, column within the burst
    reg  [ 9:0] gr_c;                                    // live columns received before this one
    reg         gr_b;
    wire [15:0] gq_h  = gq[gq_rp];
    wire [10:0] gr_k  = gq_h[10:0] + {8'd0, gr_i};
    wire [ 3:0] gr_m  = live_d[gr_k[10:2]];
    wire        gr_lv = gr_m[gr_k[1:0]] || (live_none && gr_k == 11'd0);
    wire        gr_v  = rvalid && gat && (rv_rg == RG_W) && running && !run_go;
    reg         g1_v, g1_end, g1_b;
    reg  [10:0] g1_a;                                    // {word of the 32 columns, 4-column group}
    reg  [ 1:0] g1_l;
    reg  [31:0] g1_d;
    initial begin g1_v = 1'b0; g1_end = 1'b0; end
    always @(posedge clk) begin
        if (gd_take) gq[gq_wp] <= {gd_lb, gd_n, gd_s};
        g1_v   <= gr_v && gr_lv && rst_n;
        g1_end <= gr_v && rlast && gq_h[15] && rst_n;
        g1_b   <= gr_b;
        g1_a   <= {gr_w, gr_c[9:2]};
        g1_l   <= gr_c[1:0];
        g1_d   <= live_none ? 32'd0 : rdata;             // nothing live: one column of zeros
        if (!rst_n || run_go) begin
            gq_wp <= 2'd0; gq_rp <= 2'd0; gr_w <= 3'd0; gr_i <= 3'd0; gr_c <= 10'd0; gr_b <= 1'b0;
        end else begin
            if (gd_take) gq_wp <= gq_wp + 2'd1;
            if (gr_v) begin
                gr_w <= gr_w + 3'd1;
                if (gr_w == 3'd7) begin
                    gr_i <= gr_i + 3'd1;
                    if (gr_lv) gr_c <= gr_c + 10'd1;
                end
                if (rlast) begin
                    gr_i  <= 3'd0;
                    gq_rp <= gq_rp + 2'd1;
                    if (gq_h[15]) begin gr_c <= 10'd0; gr_b <= ~gr_b; end
                end
            end
        end
    end

    // ---------------- byte compactor ----------------
    // stage a: live bytes of one word, right-justified
    reg  [31:0] ca_d;
    reg  [ 2:0] ca_n;
    reg         ca_v, ca_l, ca_w;
    initial ca_v = 1'b0;
    always @(posedge clk) begin
        ca_v <= (rx || rw) && rst_n && !run_go;
        ca_l <= r_l;
        ca_w <= rw;
        ca_n <= {2'd0, r_m[0]} + {2'd0, r_m[1]} + {2'd0, r_m[2]} + {2'd0, r_m[3]};
        ca_d <= pack4(rd, r_m);
    end
    // stage b: collect bytes; each row ends with a zero-padded word. A row end
    // that leaves bytes behind a full word sends them in the next cycle (hp).
    reg  [31:0] h_d;
    reg  [ 2:0] h_n;                                     // held bytes, 0..4
    reg         h_w_r, hp;
    reg         ex, ew;
    reg  [31:0] ed;
    initial begin ex = 1'b0; ew = 1'b0; h_n = 3'd0; hp = 1'b0; end
    wire [ 2:0] in_n = ca_v ? ca_n : 3'd0;
    wire [31:0] in_d = ca_v ? ca_d : 32'd0;
    wire [ 3:0] h_t  = {1'b0, h_n} + {1'b0, in_n};
    reg  [63:0] h_c;                                     // held and new bytes in order
    always @(*) begin
        case (h_n)
            3'd0:    h_c = {32'd0, in_d};
            3'd1:    h_c = {24'd0, in_d, h_d[ 7:0]};
            3'd2:    h_c = {16'd0, in_d, h_d[15:0]};
            3'd3:    h_c = { 8'd0, in_d, h_d[23:0]};
            default: h_c = {in_d, h_d};
        endcase
    end
    wire        h_e = hp || (h_t >= 4'd4) || (ca_v && ca_l && h_t != 4'd0);
    wire        h_x = h_t > 4'd4;                        // bytes left behind the word sent now
    always @(posedge clk) begin
        ed <= hp ? h_d : h_c[31:0];
        ex <= h_e && !(h_n != 3'd0 ? h_w_r : ca_w) && rst_n && !run_go;
        ew <= h_e &&  (h_n != 3'd0 ? h_w_r : ca_w) && rst_n && !run_go;
        if (ca_v) h_w_r <= ca_w;
        if (run_go || !rst_n) begin
            h_n <= 3'd0; hp <= 1'b0; h_d <= 32'd0;
        end else if (hp) begin                           // new bytes belong to the next row
            h_d <= in_d;
            h_n <= in_n;
            hp  <= ca_v && ca_l && (in_n != 3'd0);
        end else if (h_e) begin
            h_d <= h_c[63:32];
            h_n <= h_x ? h_t[2:0] - 3'd4 : 3'd0;
            hp  <= ca_v && ca_l && h_x;
        end else begin
            h_d <= h_c[31:0];
            h_n <= h_t[2:0];
        end
    end

    // ---------------- bias buffer ----------------
    (* ram_style = "block" *) reg [31:0] bias_mem [0:2047];
    reg [10:0] b_wa;
    always @(posedge clk) begin
        if (eb) bias_mem[b_wa] <= rd;
        if (run_go)  b_wa <= 11'd0;
        else if (eb) b_wa <= b_wa + 11'd1;
    end

    // ---------------- X bank loader + row constants ----------------
    reg         xw_en;
    reg  [ 6:0] xw_row, lx_row;
    reg  [ 8:0] xw_addr, lx_j;
    reg  [31:0] xw_data;
    reg  [ 3:0] xw_be;
    reg         tw_v;                                    // tap write
    reg  [ 6:0] tw_row;
    reg  [ 8:0] tw_a;
    reg  [31:0] tw_d;
    reg  [ 3:0] tw_be;
    wire        lx_last = ({1'b0, lx_j} == kw - 10'd1);
    always @(posedge clk) begin
        // X of a run is complete before its first result, so the two never collide
        xw_en   <= ex | tw_v;
        xw_row  <= tw_v ? tw_row : lx_row;
        xw_addr <= tw_v ? tw_a : lx_j;
        xw_data <= tw_v ? tw_d : ed;
        xw_be   <= tw_v ? tw_be : 4'b1111;
        if (run_go) begin
            lx_row <= 7'd0; lx_j <= 9'd0;
        end else if (ex) begin
            lx_j <= lx_last ? 9'd0 : lx_j + 9'd1;
            if (lx_last) lx_row <= lx_row + 7'd1;
        end
    end
    // xtap: the row sums were collected by the tap, one row per clk
    (* ram_style = "distributed" *) reg [19:0] xs_mem [0:127];
    reg         xi_v;
    reg  [ 6:0] xi_r;
    reg         ts_v, ts_f;
    reg  [ 6:0] ts_row;
    reg  signed [ 9:0] ts_s;
    wire [19:0] xs_q = xs_mem[xi_v ? xi_r : ts_row];
    always @(posedge clk) begin
        if (ts_v) xs_mem[ts_row] <= (ts_f ? 20'd0 : xs_q) + {{10{ts_s[9]}}, ts_s};
        if (!rst_n) xi_v <= 1'b0;
        else if (run_go) begin
            xi_v <= xtap; xi_r <= 7'd0;
        end else if (xi_v) begin
            xi_r <= xi_r + 7'd1;
            if ({1'b0, xi_r} == c_m - 8'd1) xi_v <= 1'b0;
        end
    end
    // stage a: sum of 4 bytes, stage b: accumulate, then one multiply per
    // column parity (even columns: w_off - 128, odd: w_off)
    reg  signed [ 9:0] xs4;
    reg                xa_v, xa_f, xa_l, xb_v;
    reg         [ 6:0] xa_row, xb_row;
    reg  signed [19:0] xsum;
    reg         [ 7:0] x_rows_done;
    wire signed [10:0] woff_e = $signed({woff[9], woff}) - 11'sd128;
    initial begin xa_v = 0; xb_v = 0; end
    always @(posedge clk) begin
        xs4    <= $signed(ed[7:0]) + $signed(ed[15:8]) + $signed(ed[23:16]) + $signed(ed[31:24]);
        xa_v   <= ex; xa_f <= (lx_j == 9'd0); xa_l <= lx_last; xa_row <= lx_row;
        if (xi_v)      xsum <= xs_q;
        else if (xa_v) xsum <= (xa_f ? 20'sd0 : xsum) + {{10{xs4[9]}}, xs4};
        xb_v   <= xi_v || (xa_v && xa_l); xb_row <= xi_v ? xi_r : xa_row;
    end
    reg  signed [31:0] pe_q, po_q;
    reg                pq_v;
    reg         [ 6:0] pq_row;
    initial pq_v = 0;
    (* ram_style = "distributed" *) reg [31:0] rowc_e [0:127];
    (* ram_style = "distributed" *) reg [31:0] rowc_o [0:127];
    always @(posedge clk) begin
        pe_q   <= woff_e * xsum;
        po_q   <= woff * xsum;
        pq_v   <= xb_v; pq_row <= xb_row;
        if (pq_v) begin
            rowc_e[pq_row] <= pe_q + kconst_r;
            rowc_o[pq_row] <= po_q + kconst_r;
        end
        if (run_go)    x_rows_done <= 8'd0;
        else if (pq_v) x_rows_done <= x_rows_done + 8'd1;
    end
    reg [1:0] x_ld;
    always @(posedge clk) x_ld <= (run_go || !running) ? 2'b00 : {x_ld[0], c_keepx || (x_rows_done == c_m)};
    wire x_loaded = x_ld[1];

    // ---------------- weight FIFO (first-word fall-through) ----------------
    (* ram_style = "distributed" *) reg [31:0] wf_mem [0:WF_DEPTH-1];
    reg  [7:0]  wf_wp, wf_rp;
    wire        wf_pop;
    wire [31:0] wf_head = wf_mem[wf_rp];
    always @(posedge clk) if (ew) wf_mem[wf_wp] <= ed;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wf_wp <= 8'd0; wf_rp <= 8'd0; wf_count <= 9'd0;
        end else if (run_go) begin
            wf_wp <= 8'd0; wf_rp <= 8'd0; wf_count <= 9'd0;
        end else begin
            if (ew)     wf_wp <= wf_wp + 8'd1;
            if (wf_pop) wf_rp <= wf_rp + 8'd1;
            wf_count <= wf_count + {8'd0, ew} - {8'd0, wf_pop};
        end
    end
`ifdef VERILATOR
    always @(posedge clk) if (ew && !wf_pop && wf_count >= WF_DEPTH) $fatal(1, "weight FIFO overflow");
`endif

    // ------------------------------------------------------------------
    // column buffers: bank b holds the 4 columns of one pass
    // (gat: of the 8 passes of one block); one memory per column of a pass,
    // address {b, 00, word} (gat: {b, pass, word})
    // ------------------------------------------------------------------
    reg         ld_b, ld_done;
    reg  [ 1:0] ld_c;
    reg  [ 8:0] ld_i;
    reg  [11:0] ld_n;
    reg  [ 1:0] cb_full;
    wire        vb_ok   = (ld_n[11:6] < 6'd2) || ({1'b0, blocks_written} + 7'd1 >= {1'b0, ld_n[11:6]});
    assign      wf_pop  = running && !run_go && !ld_done && (wf_count != 9'd0) &&
                          (v1 ? (x_loaded && vb_ok) : !cb_full[ld_b]);
    wire        ld_endc = ({1'b0, ld_i} == kw - 10'd1);
    wire        ld_lastn = (ld_n == c_n - 12'd1);
    wire        ld_endp = ld_endc && (ld_c == 2'd3 || ld_lastn);
    // write port: a whole word of one column, or (gat) one byte of each of the 4
    // columns. The bytes above it are cleared, which pads the last word with 0.
    reg  [ 3:0] cw_v, cw_be;
    reg  [11:0] cw_a;
    reg  [31:0] cw_d;
    initial cw_v = 4'd0;
    always @(posedge clk) begin
        cw_v  <= g1_v ? 4'b1111 : wf_pop ? (4'b0001 << ld_c) : 4'b0000;
        cw_be <= g1_v ? (4'b1111 << g1_l) : 4'b1111;
        cw_a  <= g1_v ? {g1_b, g1_a} : {ld_b, 2'b00, ld_i};
        cw_d  <= g1_v ? g1_d : wf_head;
    end
    wire [31:0] cb_q [0:3];
    wire [11:0] cb_ra;
    genvar gc;
    generate
        for (gc = 0; gc < 4; gc = gc + 1) begin : cb
            (* ram_style = "block" *) reg [31:0] mem [0:4095];
            reg  [31:0] q;
            wire [ 7:0] gb = cw_d[8*gc +: 8];
            // cw_be[0] = 1: byte lane 0 or a whole word
            wire [31:0] wd = !gat ? cw_d : cw_be[0] ? {24'd0, gb} : cw_be[1] ? {16'd0, gb, 8'd0} :
                             cw_be[2] ? {8'd0, gb, 16'd0} : {gb, 24'd0};
            always @(posedge clk) begin
                if (cw_v[gc] && cw_be[0]) mem[cw_a][ 7: 0] <= wd[ 7: 0];
                if (cw_v[gc] && cw_be[1]) mem[cw_a][15: 8] <= wd[15: 8];
                if (cw_v[gc] && cw_be[2]) mem[cw_a][23:16] <= wd[23:16];
                if (cw_v[gc] && cw_be[3]) mem[cw_a][31:24] <= wd[31:24];
                if (en) q <= mem[cb_ra];
            end
            assign cb_q[gc] = q;
        end
    endgenerate
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ld_b <= 1'b0; ld_done <= 1'b0; ld_c <= 2'd0; ld_i <= 9'd0; ld_n <= 12'd0; cb_full <= 2'b00;
        end else if (run_go) begin
            ld_b <= 1'b0; ld_done <= 1'b0; ld_c <= 2'd0; ld_i <= 9'd0; ld_n <= 12'd0; cb_full <= 2'b00;
        end else begin
            if (wf_pop) begin
                ld_i <= ld_endc ? 9'd0 : ld_i + 9'd1;
                if (ld_endc) begin
                    ld_n <= ld_n + 12'd1;
                    ld_c <= ld_c + 2'd1;
                    if (ld_lastn) ld_done <= 1'b1;
                end
                if (ld_endp) ld_b <= ~ld_b;
            end
            cb_full <= (cb_full | ((wf_pop && ld_endp && !v1) ? (2'b01 << ld_b) : 2'b00)
                                | (g1_end ? (2'b01 << g1_b) : 2'b00))
                       & ~(cb_rel ? (2'b01 << is_b) : 2'b00);
        end
    end

    // ------------------------------------------------------------------
    // single-row dot product: pop | offsets | products | sum of 4 | accumulate
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [31:0] vx_mem [0:511];
    reg  [31:0] vx_q, vw;
    reg  [ 4:0] vv, vf, vl;                              // valid, first, last word of a column
    reg  [11:0] vn1, vn2, vn3, vn4, vn5;
    reg  signed [ 9:0] vo [0:3];
    reg  signed [ 9:0] vk [0:3];
    (* use_dsp = "yes" *) reg signed [19:0] vp [0:3];
    reg  signed [21:0] vs;
    reg  signed [31:0] vacc;
    integer vi;
    initial begin vv = 5'd0; end
    always @(posedge clk) begin
        if (ex && lx_row == 7'd0) vx_mem[lx_j] <= ed;
        vx_q <= vx_mem[ld_i];
        vw   <= wf_head;
        vv   <= (run_go || !rst_n) ? 5'd0 : {vv[3:0], wf_pop && v1};
        vf   <= {vf[3:0], ld_i == 9'd0};
        vl   <= {vl[3:0], ld_endc};
        vn1  <= ld_n; vn2 <= vn1; vn3 <= vn2; vn4 <= vn3; vn5 <= vn4;
        for (vi = 0; vi < 4; vi = vi + 1) begin
            vo[vi] <= $signed(vx_q[8*vi +: 8]) + inoff;
            vk[vi] <= $signed(vw[8*vi +: 8]) + woff;
            vp[vi] <= vo[vi] * vk[vi];
        end
        vs <= vp[0] + vp[1] + vp[2] + vp[3];
        if (vv[3]) vacc <= (vf[3] ? 32'sd0 : vacc) + {{10{vs[21]}}, vs};
    end
    wire v_done = vv[4] && vl[4];                        // vacc is the sum of column vn5
    wire v_tend = (vn5[5:0] == 6'd63) || (vn5 == c_n - 12'd1);

    // ------------------------------------------------------------------
    // issue unit: one pass = K uninterrupted cycles (4 slots per word)
    // ------------------------------------------------------------------
    reg         is_run, is_fin;
    reg  [10:0] is_ka;                       // {word, slot}
    reg  [11:0] is_n;                        // first column of the pass
    reg  [ 8:0] gap;
    reg  [ 5:0] blocks_written;
    wire        is_kl  = ({1'b0, is_ka} == ke - 12'd1);
    wire [ 5:0] is_blk = is_n[11:6];
    wire        blk_ok = (is_n[5:0] != 6'd0) || (is_blk < 6'd2) ||
                         ({1'b0, blocks_written} + 7'd1 >= {1'b0, is_blk});
    wire [12:0] is_nx  = {1'b0, is_n} + 13'd4;
    wire        is_ble = !gat || (is_n[4:2] == 3'd7);     // pass releases its bank
    wire        is_nb  = is_ble ? ~is_b : is_b;
    assign      cb_rel = en && is_run && is_kl && is_ble;
    assign      cb_ra  = {is_b, gat ? is_n[4:2] : {2'b00, is_ka[10]}, is_ka[9:2]};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            is_run <= 1'b0; is_fin <= 1'b1; is_ka <= 11'd0; is_n <= 12'd0; is_b <= 1'b0; gap <= 9'd0;
        end else if (run_go) begin
            is_run <= 1'b0; is_fin <= 1'b0; is_ka <= 11'd0; is_n <= 12'd0; is_b <= 1'b0; gap <= 9'd0;
        end else if (en) begin
            if (gap != 9'd0) gap <= gap - 9'd1;
            if (is_run) begin
                is_ka <= is_ka + 11'd1;
                if (is_kl) begin
                    is_run <= 1'b0;
                    is_ka  <= 11'd0;
                    is_n   <= is_nx[11:0];
                    is_b   <= is_nb;
                    gap    <= gap_r;
                    if (is_nx >= {1'b0, c_n}) is_fin <= 1'b1;
                    else if (gap_r == 9'd0 && cb_full[is_nb] && (is_nx[5:0] != 6'd0)) is_run <= 1'b1;
                end
            end else if (running && x_loaded && !is_fin && cb_full[is_b] && blk_ok && gap <= 9'd1) begin
                is_run <= 1'b1;
            end
        end
    end

    // ---------------- column-buffer read, packing, array head ----------------
    reg         p_v, p_f, p_l;
    reg  [10:0] p_ka;
    reg         h_f, h_l;
    reg  [10:0] h_ka;
    reg  [31:0] h_w;
    initial begin p_v = 0; h_f = 0; h_l = 0; end
    always @(posedge clk) if (en) begin
        p_v   <= is_run && rst_n;
        p_f   <= (is_ka[10:2] == 9'd0);
        p_l   <= ({1'b0, is_ka[10:2]} == kw - 10'd1);
        p_ka  <= is_ka;
        h_f   <= p_f;
        h_l   <= p_v && p_l;
        h_ka  <= p_ka + {1'b0, xtap, 9'd0};             // xtap: X starts at word 128
        h_w   <= {p_o1, ~p_e1[7], p_e1[6:0], p_o0, ~p_e0[7], p_e0[6:0]};
    end
    wire [31:0] cbe_q = p_ka[1] ? cb_q[2] : cb_q[0];
    wire [31:0] cbo_q = p_ka[1] ? cb_q[3] : cb_q[1];
    wire [ 7:0] p_e0 = p_ka[0] ? cbe_q[23:16] : cbe_q[ 7: 0];
    wire [ 7:0] p_e1 = p_ka[0] ? cbe_q[31:24] : cbe_q[15: 8];
    wire [ 7:0] p_o0 = p_ka[0] ? cbo_q[23:16] : cbo_q[ 7: 0];
    wire [ 7:0] p_o1 = p_ka[0] ? cbo_q[31:24] : cbo_q[15: 8];

    // ------------------------------------------------------------------
    // column constants cc[c] = B[n+c] + in_off * sum_k W[n+c][k]
    // H = cycle in which the last slot of a pass is at the array head
    // ------------------------------------------------------------------
    reg  signed [ 8:0] e2, o2;
    reg                q_v, q_f, q_pr;
    reg  signed [19:0] se [0:1];
    reg  signed [19:0] so [0:1];
    always @(posedge clk) if (en) begin
        e2   <= $signed(p_e0) + $signed(p_e1);
        o2   <= $signed(p_o0) + $signed(p_o1);
        q_v  <= p_v; q_f <= p_f && !p_ka[0]; q_pr <= p_ka[1];
        if (q_v) begin
            se[q_pr] <= (q_f ? 20'sd0 : se[q_pr]) + {{11{e2[8]}}, e2};
            so[q_pr] <= (q_f ? 20'sd0 : so[q_pr]) + {{11{o2[8]}}, o2};
        end
    end
    // sums of columns 0..3 are final in cycles H-1, H-1, H+1, H+1 and are
    // multiplied in H-1, H, H+1, H+2
    reg  [ 9:0] hs;                          // hs[i]: i cycles after p_v of the last slot (H-1)
    reg  [11:0] cc_n;
    wire        p_end = p_v && p_l && (p_ka[1:0] == 2'd3);
    initial hs = 10'd0;
    always @(posedge clk)
        if (run_go || !rst_n) hs <= 10'd0;
        else if (en)          hs <= {hs[8:0], p_end};
    // hs[0] is high in cycle H
    wire        m_v  = p_end | hs[0] | hs[1] | hs[2];
    wire [ 1:0] m_c  = p_end ? 2'd0 : hs[0] ? 2'd1 : hs[1] ? 2'd2 : 2'd3;
    wire signed [19:0] m_s = m_c[1] ? (m_c[0] ? so[1] : se[1]) : (m_c[0] ? so[0] : se[0]);
    reg  signed [29:0] cprod;
    reg         [31:0] bias_q;
    reg         [ 1:0] m_c1;
    reg                m_v1;
    reg         [31:0] cn [0:3];
    reg         [31:0] cc [0:3];
    integer i;
    always @(posedge clk) if (en || v1) bias_q <= bias_mem[v1 ? vn4[10:0] : {cc_n[10:2], m_c}];
    always @(posedge clk) if (run_go) cc_n <= 12'd0; else if (en) begin
        cprod  <= inoff * m_s;
        m_c1   <= m_c;
        m_v1   <= m_v;
        if (m_v1) cn[m_c1] <= (c_hasb ? bias_q : 32'd0) + {{2{cprod[29]}}, cprod};
        if (hs[2]) cc_n <= cc_n + 12'd4;
        // column 0 one cycle early: with K = 4 its successor is already due
        if (hs[4]) cc[0] <= cn[0];
        if (hs[5]) for (i = 1; i < 4; i = i + 1) cc[i] <= cn[i];
    end

    // ------------------------------------------------------------------
    // systolic array
    // ------------------------------------------------------------------
    wire [31:0]   ch_w  [0:NPE];
    wire [10:0]   ch_ka [0:NPE];
    wire          ch_f  [0:NPE];
    wire          ch_l  [0:NPE];
    wire [AW-1:0] sh0   [0:NPE];
    wire [AW-1:0] sh1   [0:NPE];
    assign ch_w[0] = h_w; assign ch_ka[0] = h_ka; assign ch_f[0] = h_f; assign ch_l[0] = h_l;
    assign sh0[NPE] = {AW{1'b0}};
    assign sh1[NPE] = {AW{1'b0}};
    genvar g;
    generate
        for (g = 0; g < NPE; g = g + 1) begin : pe
            fc_pe #(.AW(AW)) u_pe (
                .clk(clk), .ph_n(~en),
                .in_w(ch_w[g]), .in_ka(ch_ka[g]), .in_first(ch_f[g]), .in_last(ch_l[g]),
                .out_w(ch_w[g+1]), .out_ka(ch_ka[g+1]), .out_first(ch_f[g+1]), .out_last(ch_l[g+1]),
                .ld_en(xw_en && (xw_row == g)), .ld_addr(xw_addr), .ld_data(xw_data), .ld_be(xw_be),
                .sh_in0(sh0[g+1]), .sh_in1(sh1[g+1]), .sh_out0(sh0[g]), .sh_out1(sh1[g])
            );
        end
    endgenerate

    // ------------------------------------------------------------------
    // drain: row r of columns 0 / 1 leaves chain 0 in H+4+2r / H+5+2r and
    // columns 2 / 3 leave chain 1 two cycles later; chain 0 is delayed by two
    // ------------------------------------------------------------------
    reg  [AW-1:0] s0a, s0b;
    reg           dr_act;
    reg  [ 7:0]   dr_cnt;                    // {row, column lsb}
    reg  [11:0]   dr_n, dr_n_nx;
    wire          dr_go   = hs[5];           // cycle H+5
    wire          dr_last = ({1'b0, dr_cnt} == {c_m, 1'b0} - 9'd1);
    always @(posedge clk) if (en) begin
        s0a <= sh0[0];
        s0b <= s0a;
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dr_act <= 1'b0; dr_cnt <= 8'd0; dr_n <= 12'd0; dr_n_nx <= 12'd0;
        end else if (run_go) begin
            dr_act <= 1'b0; dr_cnt <= 8'd0; dr_n <= 12'd0; dr_n_nx <= 12'd0;
        end else if (en && dr_go) begin
            dr_act <= 1'b1; dr_cnt <= 8'd0; dr_n <= dr_n_nx; dr_n_nx <= dr_n_nx + 12'd4;
        end else if (en && dr_act) begin
            dr_cnt <= dr_cnt + 8'd1;
            if (dr_last) dr_act <= 1'b0;
        end
    end
    wire [ 6:0] dr_row  = dr_cnt[7:1];
    wire        dr_o    = dr_cnt[0];
    wire [12:0] dr_c0   = {1'b0, dr_n[11:2], 1'b0, dr_o};
    wire [12:0] dr_c1   = {1'b0, dr_n[11:2], 1'b1, dr_o};
    wire        dr_tend = dr_last && (dr_n[5:2] == 4'd15 || ({1'b0, dr_n} + 13'd4 >= {1'b0, c_n}));
    wire [31:0] rowc_rd = dr_o ? rowc_o[dr_row] : rowc_e[dr_row];

    // tag = {tile end, we1, we0, blk[5:0], col[5:2], col[0], row[6:0]}
    localparam TW = 21;
    reg            qi_v;
    reg  [31:0]    qi_a0, qi_a1, qi_c0, qi_c1;
    reg  [TW-1:0]  qi_t;
    initial qi_v = 1'b0;
    // held for one slot, taken by the requantisers in its second clk cycle
    wire qi_go = qi_v && (en || v1);
    always @(posedge clk) if (v1) begin
        qi_v  <= v_done && !run_go && rst_n;
        qi_a0 <= vacc;
        qi_a1 <= vacc;
        qi_c0 <= c_hasb ? bias_q : 32'd0;
        qi_c1 <= c_hasb ? bias_q : 32'd0;
        qi_t  <= {v_tend, vn5[1], !vn5[1], vn5[11:6], vn5[5:2], vn5[0], 7'd0};
    end else if (en) begin
        qi_v  <= dr_act && !run_go && rst_n;
        qi_a0 <= {{(32-AW){s0b[AW-1]}}, s0b};
        qi_a1 <= {{(32-AW){sh1[0][AW-1]}}, sh1[0]};
        qi_c0 <= cc[{1'b0, dr_o}] + rowc_rd;
        qi_c1 <= cc[{1'b1, dr_o}] + rowc_rd;
        qi_t  <= {dr_tend, dr_c1 < {1'b0, c_n}, dr_c0 < {1'b0, c_n}, dr_n[11:6], dr_n[5:2], dr_o, dr_row};
    end

    wire          rq_v;
    wire [ 7:0]   rq_q0, rq_q1;
    wire [TW-1:0] rq_t;
    fc_requant #(.TAGW(TW)) u_rq0 (
        .clk(clk), .rst_n(rst_n), .i_v(qi_go), .i_acc(qi_a0), .i_cc(qi_c0), .i_tag(qi_t),
        .mult(c_mult), .shift(c_shift), .out_off(c_outoff), .act_min(c_amin), .act_max(c_amax),
        .o_v(rq_v), .o_q(rq_q0), .o_tag(rq_t), .o_raw());
    fc_requant #(.TAGW(1)) u_rq1 (
        .clk(clk), .rst_n(rst_n), .i_v(qi_go), .i_acc(qi_a1), .i_cc(qi_c1), .i_tag(1'b0),
        .mult(c_mult), .shift(c_shift), .out_off(c_outoff), .act_min(c_amin), .act_max(c_amax),
        .o_v(), .o_q(rq_q1), .o_tag(), .o_raw());

    // ------------------------------------------------------------------
    // live-column record: 4 bits per pass, set if any row of the column differs
    // from the output zero point
    // ------------------------------------------------------------------
    reg         lv_v, lv_f, lv_e, lv_o;
    reg  [ 1:0] lv_nz;
    reg  [ 8:0] lv_a;
    reg  [ 3:0] lv_acc;
    wire [ 3:0] lv_new = lv_o ? {lv_nz[1], 1'b0, lv_nz[0], 1'b0} : {1'b0, lv_nz[1], 1'b0, lv_nz[0]};
    wire [ 3:0] lv_or  = (lv_f ? 4'd0 : lv_acc) | lv_new;
    initial lv_v = 1'b0;
    always @(posedge clk) begin
        lv_v  <= rq_v && c_rec && rst_n && !run_go;
        lv_f  <= (rq_t[6:0] == 7'd0) && !rq_t[7] && (!v1 || rq_t[18]);
        lv_e  <= ({1'b0, rq_t[6:0]} == c_m - 8'd1) && rq_t[7] && (!v1 || rq_t[19]);
        lv_o  <= rq_t[7];
        lv_nz <= {rq_t[19] && (rq_q1 != c_outoff[7:0]), rq_t[18] && (rq_q0 != c_outoff[7:0])};
        lv_a  <= {rq_t[16:12], rq_t[11:8]};
        if (lv_v) lv_acc <= lv_or;
        if (lv_v && lv_e) live_mem[lv_a] <= lv_or;
        if (lv_v && lv_e) live_d[lv_a]   <= lv_or;
        if (run_go && c_rec) live_n <= 12'd0;
        else if (lv_v && lv_e)
            live_n <= live_n + {11'd0, lv_or[0]} + {11'd0, lv_or[1]} + {11'd0, lv_or[2]} + {11'd0, lv_or[3]};
    end

    // ------------------------------------------------------------------
    // output tile: 2 x (128 rows x 64 bytes), or 2 x (64 rows x 128 bytes)
    // transposed. Two 16-bit banks, bank = col[1] ^ row[1], so the values of
    // columns c and c+2 are written together and a whole word is read at once.
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [15:0] ob0 [0:4095];
    (* ram_style = "block" *) reg [15:0] ob1 [0:4095];
    wire        o_tend = rq_t[20];
    wire [ 1:0] o_we   = rq_v ? rq_t[19:18] : 2'b00;
    wire [ 5:0] o_blk  = rq_t[17:12];
    wire [ 3:0] o_c    = rq_t[11:8];
    wire        o_o    = rq_t[7];
    wire [ 6:0] o_row  = rq_t[6:0];
    wire        o_buf  = o_blk[0];
    wire        o_sw   = o_row[1];           // value 0 goes to bank row[1]
    wire [11:0] oa_v0  = c_trn ? {o_buf, o_c, 1'b0, o_o, o_row[6:2]} : {o_buf, o_row, o_c};
    wire [11:0] oa_v1  = c_trn ? {o_buf, o_c, 1'b1, o_o, o_row[6:2]} : {o_buf, o_row, o_c};
    wire        o_bl   = c_trn ? o_row[0] : o_o;
    wire [ 1:0] o_be   = o_bl ? 2'b10 : 2'b01;
    // registered write port
    reg  [11:0] w0_a, w1_a;
    reg  [ 1:0] w0_e, w1_e;
    reg  [ 7:0] w0_d, w1_d;
    reg         tend_v;
    reg  [ 5:0] tend_b;
    initial begin w0_e = 0; w1_e = 0; tend_v = 0; end
    always @(posedge clk) begin
        w0_a <= o_sw ? oa_v1 : oa_v0;  w0_d <= o_sw ? rq_q1 : rq_q0;
        w1_a <= o_sw ? oa_v0 : oa_v1;  w1_d <= o_sw ? rq_q0 : rq_q1;
        w0_e <= (o_sw ? o_we[1] : o_we[0]) ? o_be : 2'b00;
        w1_e <= (o_sw ? o_we[0] : o_we[1]) ? o_be : 2'b00;
        tend_v <= rq_v && o_tend && !run_go;
        tend_b <= o_blk;
    end
    reg  [11:0] ob_ra;
    wire        ob_re;
    reg  [15:0] ob0_q, ob1_q;
    reg         ob_sw;
    always @(posedge clk) begin
        if (w0_e[0]) ob0[w0_a][ 7:0] <= w0_d;
        if (w0_e[1]) ob0[w0_a][15:8] <= w0_d;
        if (ob_re) ob0_q <= ob0[ob_ra];
    end
    always @(posedge clk) begin
        if (w1_e[0]) ob1[w1_a][ 7:0] <= w1_d;
        if (w1_e[1]) ob1[w1_a][15:8] <= w1_d;
        if (ob_re) ob1_q <= ob1[ob_ra];
    end
    assign wdata = ob_sw ? {ob0_q, ob1_q} : {ob1_q, ob0_q};

    // ------------------------------------------------------------------
    // AXI write engine: address side (one burst per output row, split at 4 KB)
    // and data side (one beat per clk) coupled by a 2-entry burst queue
    // ------------------------------------------------------------------
    localparam WS_IDLE = 2'd0, WS_ROW = 2'd1, WS_AW = 2'd2, WS_TILE = 2'd3;
    reg  [ 1:0] ws;
    reg         wr_buf;
    reg  [ 1:0] blk_full;
    reg  [ 5:0] blk_idx [0:1];
    reg  [31:0] tile_base, row_base, aw_base;
    reg  [ 7:0] tile_bw, tile_nr;
    reg  [ 6:0] wr_row;
    reg  [ 5:0] row_words, row_left;
    reg  [ 4:0] aw_j;
    reg  [ 1:0] b_pend;
    wire [ 5:0] cur_blk = blk_idx[wr_buf];
    wire [11:0] n_rem   = c_n - {cur_blk, 6'd0};
    wire [ 6:0] tile_b  = (n_rem >= 12'd64) ? 7'd64 : n_rem[6:0];
    wire [10:0] to4k_w  = 11'd1024 - {1'b0, aw_base[11:2]};
    wire [ 5:0] wbl     = ({5'd0, row_left} > to4k_w) ? to4k_w[5:0] : row_left;
    wire        aw_fire = awvalid && awready;
    // burst queue: {row, first word, beats, contains the end of the row}
    reg  [19:0] bq [0:1];
    reg         bq_wp, bq_rp;
    reg  [ 1:0] bq_n;
    reg  [19:0] aw_desc;
    reg         ds_act;                      // data side is inside a burst
    reg  [ 5:0] ds_left;
    reg  [ 6:0] ds_row;
    reg  [ 4:0] ds_j;
    reg         ds_eor;
    wire        ds_adv  = !wvalid || (wready && !tp_en); // tap: at most one beat every 2 clk
    wire        ds_beat = ds_act && ds_adv;
    wire        ds_end  = (ds_left == 6'd1);
    wire        bq_pop  = (bq_n != 2'd0) && (!ds_act || (ds_beat && ds_end));
    wire [19:0] bq_h    = bq[bq_rp];
    wire        tile_done = (bq_n == 2'd0) && !ds_act && !wvalid && !awvalid;
    assign      ob_re   = ds_beat;
    always @(*) ob_ra = c_trn ? {wr_buf, ds_row[5:0], ds_j} : {wr_buf, ds_row, ds_j[3:0]};
    wire [ 3:0] strb_e  = (tile_bw[1:0] == 2'd0) ? 4'b1111 : ((4'b0001 << tile_bw[1:0]) - 4'b0001);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ws <= WS_IDLE; wr_buf <= 1'b0; blk_full <= 2'b00; tile_base <= 32'd0; row_base <= 32'd0;
            aw_base <= 32'd0; tile_bw <= 8'd0; tile_nr <= 8'd0; wr_row <= 7'd0; row_words <= 6'd0;
            row_left <= 6'd0; aw_j <= 5'd0; b_pend <= 2'd0; blocks_written <= 6'd0;
            awvalid <= 1'b0; awaddr <= 32'd0; awlen <= 8'd0; aw_desc <= 20'd0;
            bq_wp <= 1'b0; bq_rp <= 1'b0; bq_n <= 2'd0;
            ds_act <= 1'b0; ds_left <= 6'd0; ds_row <= 7'd0; ds_j <= 5'd0; ds_eor <= 1'b0;
            wvalid <= 1'b0; wlast <= 1'b0; wstrb <= 4'hF; ob_sw <= 1'b0;
        end else if (run_go) begin
            ws <= WS_IDLE; wr_buf <= 1'b0; blk_full <= 2'b00; tile_base <= {c_y[31:2], 2'b00};
            blocks_written <= 6'd0; b_pend <= 2'd0; bq_n <= 2'd0; bq_wp <= 1'b0; bq_rp <= 1'b0;
            awvalid <= 1'b0; ds_act <= 1'b0; wvalid <= 1'b0;
        end else begin
            if (tend_v) begin
                blk_full[tend_b[0]] <= 1'b1;
                blk_idx[tend_b[0]]  <= tend_b;
            end
            // awvalid counts as outstanding from the moment it is raised
            b_pend <= b_pend + {1'b0, (ws == WS_AW) && !awvalid && (b_pend < 2'd2)} - {1'b0, bvalid};

            case (ws)
                WS_IDLE: if (blk_full[wr_buf]) begin
                    tile_bw   <= c_trn ? c_m : {1'b0, tile_b};
                    tile_nr   <= c_trn ? {1'b0, tile_b} : c_m;
                    row_base  <= tile_base;
                    tile_base <= tile_base + {16'd0, c_tstr[15:2], 2'b00};
                    wr_row    <= 7'd0;
                    ws        <= WS_ROW;
                end
                WS_ROW: begin
                    row_left  <= tile_bw[7:2] + {5'd0, tile_bw[1:0] != 2'd0};
                    aw_base   <= row_base;
                    row_base  <= row_base + {16'd0, c_rstr[15:2], 2'b00};
                    aw_j      <= 5'd0;
                    ws        <= WS_AW;
                end
                WS_AW: begin
                    if (!awvalid) begin
                        if (b_pend < 2'd2) begin
                            awvalid <= 1'b1;
                            awaddr  <= aw_base;
                            awlen   <= {2'd0, wbl} - 8'd1;
                            aw_desc <= {1'b0, row_left == wbl, wbl, aw_j, wr_row};
                        end
                    end else if (awready) begin
                        awvalid  <= 1'b0;
                        aw_base  <= aw_base + {24'd0, aw_desc[17:12], 2'b00};
                        aw_j     <= aw_j + aw_desc[16:12];
                        row_left <= row_left - aw_desc[17:12];
                        if (aw_desc[18]) begin
                            if ({1'b0, wr_row} == tile_nr - 8'd1) ws <= WS_TILE;
                            else begin
                                wr_row <= wr_row + 7'd1;
                                ws     <= WS_ROW;
                            end
                        end
                    end
                end
                default: if (tile_done) begin
                    blk_full[wr_buf] <= 1'b0;
                    wr_buf           <= ~wr_buf;
                    blocks_written   <= blocks_written + 6'd1;
                    ws               <= WS_IDLE;
                end
            endcase

            // burst queue
            if (aw_fire) begin bq[bq_wp] <= aw_desc; bq_wp <= ~bq_wp; end
            if (bq_pop) bq_rp <= ~bq_rp;
            bq_n <= bq_n + {1'b0, aw_fire} - {1'b0, bq_pop};

            // data side
            if (ds_adv) wvalid <= ds_act;
            else if (wready) wvalid <= 1'b0;
            if (ds_beat) begin
                wlast   <= ds_end;
                wstrb   <= (ds_end && ds_eor) ? strb_e : 4'b1111;
                ob_sw   <= ds_row[1];
                ds_j    <= ds_j + 5'd1;
                ds_left <= ds_left - 6'd1;
                if (ds_end) ds_act <= 1'b0;
            end
            if (bq_pop) begin
                ds_act  <= 1'b1;
                ds_row  <= bq_h[6:0];
                ds_j    <= bq_h[11:7];
                ds_left <= bq_h[17:12];
                ds_eor  <= bq_h[18];
            end
        end
    end

    // ------------------------------------------------------------------
    // tap: the live bytes of every word written to memory are appended to the
    // row's X in the PE banks (two writes, a word may straddle two bank words)
    // ------------------------------------------------------------------
    reg  [ 6:0] tm_row;
    reg         tm_f, tm_t0;                             // first word of a row / tile 0
    reg         t0_v, t0_f, t0_t0, t1_v, t1_f, t1_t0, t2_v;
    reg  [ 6:0] t0_row, t1_row, t2_row;
    reg  [ 3:0] t0_m;
    reg  [31:0] t0_d, t1_d;
    reg  [ 2:0] t1_n;
    reg  [11:0] t_base, t_pos;                           // live columns before this tile / so far in this row
    reg  [ 9:0] t2_w;
    reg  [31:0] t2_d;
    initial begin t0_v = 1'b0; t1_v = 1'b0; t2_v = 1'b0; tw_v = 1'b0; ts_v = 1'b0; end
    wire [11:0] t_new = t1_t0 ? 12'd0 : t_pos;           // first row of a tile: end of the last row
    wire [11:0] t_cur = !t1_f ? t_pos : (t1_row == 7'd0) ? t_new : t_base;
    wire [63:0] t_sh  = {32'd0, t1_d} << {t_cur[1:0], 3'd0};
    wire [ 2:0] t_x   = {1'b0, t_cur[1:0]} + t1_n;       // >= 4: the next bank word is reached
    always @(posedge clk) begin
        if (ds_beat) begin
            tm_row <= ds_row;
            tm_f   <= (ds_j == 5'd0);
            tm_t0  <= (cur_blk == 6'd0);
            tm_a   <= {cur_blk[4:0], ds_j[3:0]};
        end
        t0_v <= wvalid && wready && tp_en && rst_n && !run_go;
        t0_d <= wdata; t0_m <= lda_q; t0_row <= tm_row; t0_f <= tm_f; t0_t0 <= tm_t0;
        // live bytes, right-justified
        t1_v <= t0_v; t1_row <= t0_row; t1_f <= t0_f; t1_t0 <= t0_t0;
        t1_n <= {2'd0, t0_m[0]} + {2'd0, t0_m[1]} + {2'd0, t0_m[2]} + {2'd0, t0_m[3]};
        t1_d <= pack4(t0_d, t0_m);
        // row sums, position
        ts_v   <= t1_v; ts_row <= t1_row; ts_f <= t1_f && t1_t0;
        ts_s   <= $signed(t1_d[7:0]) + $signed(t1_d[15:8]) + $signed(t1_d[23:16]) + $signed(t1_d[31:24]);
        if (t1_v) begin
            t_pos <= t_cur + {9'd0, t1_n};
            if (t1_f && t1_row == 7'd0) t_base <= t_new;
        end
        // two bank writes; bytes above the live ones are cleared (overwritten by the next word)
        t2_v <= t1_v && t_x[2];
        t2_w <= t_cur[11:2] + 10'd1;
        t2_d <= t_sh[63:32];
        t2_row <= t1_row;
        if (t1_v) begin
            tw_v <= (t_cur[11:2] < 10'd384);
            tw_row <= t1_row; tw_a <= t_cur[10:2] + 9'd128; tw_d <= t_sh[31:0]; tw_be <= 4'b1111 << t_cur[1:0];
        end else begin
            tw_v <= t2_v && (t2_w < 10'd384);
            tw_row <= t2_row; tw_a <= t2_w[8:0] + 9'd128; tw_d <= t2_d; tw_be <= 4'b1111;
        end
        if (!rst_n || run_go) begin t1_v <= 1'b0; t2_v <= 1'b0; tw_v <= 1'b0; ts_v <= 1'b0; end
    end

    // bytes selected by a mask, right-justified, zero-filled
    function [31:0] pack4(input [31:0] d, input [3:0] m);
        begin
            pack4[7:0] = m[0] ? d[7:0] : m[1] ? d[15:8] : m[2] ? d[23:16] : m[3] ? d[31:24] : 8'd0;
            case (m)
                4'b0011, 4'b0111, 4'b1011, 4'b1111: pack4[15:8] = d[15: 8];
                4'b0101, 4'b0110, 4'b1101, 4'b1110: pack4[15:8] = d[23:16];
                4'b1001, 4'b1010, 4'b1100:          pack4[15:8] = d[31:24];
                default:                            pack4[15:8] = 8'd0;
            endcase
            case (m)
                4'b0111, 4'b1111:          pack4[23:16] = d[23:16];
                4'b1011, 4'b1101, 4'b1110: pack4[23:16] = d[31:24];
                default:                   pack4[23:16] = 8'd0;
            endcase
            pack4[31:24] = (m == 4'b1111) ? d[31:24] : 8'd0;
        end
    endfunction

    assign finish = running && !run_go && (v1 ? ld_done : is_fin) && (blocks_written == nblocks_r) &&
                    (ws == WS_IDLE) && (b_pend == 2'd0);
endmodule
