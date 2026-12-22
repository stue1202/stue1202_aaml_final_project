`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// NPU : int8 matrix-multiply accelerator for BERT-Medium (AAML 2026 final)
//
// One run computes, bit-exactly with TFLM's int8 FullyConnected / BatchMatMul
// reference kernels (per-tensor quantisation):
//
//   Y[m][n] = clamp( MBQM( sum_k (X[m][k]+in_off) * (W[n][k]+w_off) + B[n],
//                          mult, shift ) + out_off, act_min, act_max )
//
//   X : M x K int8, row-major, any byte alignment        (1 <= M <= 128)
//   W : N x K int8, row-major, any byte alignment        (1 <= N <= 2048)
//   B : N int32 (optional, 4-byte aligned)               (1 <= K <= 2048)
//   Y : M x N int8, row-major, any byte alignment
//
// The product is expanded as
//   sum x*w + in_off*sum_k W[n][k] + w_off*sum_k X[m][k] + K*in_off*w_off
// so the PEs only need int8 x int8 multipliers:
//   * sum_k W[n][k] is accumulated at the array head  -> column constant
//   * sum_k X[m][k] is accumulated while X is loaded  -> row constant
//
// Architecture
//   * 128-PE 1-D systolic array. PE r keeps token row X[r][*] in a private
//     BRAM bank, so every W byte fetched from DDR is reused by all M rows.
//   * W enters PE 0 one k per cycle and hops one PE per cycle. When K % 4 == 0
//     two columns (n, n+1) are sent per pass, packed as w1*2^16 + w0, and each
//     PE does both MACs with one DSP48 multiply (x * packed weight).
//   * X rows and the W stream are realigned to byte lane 0 by a byte aligner.
//   * Per-column results are drained through a shift chain into a pipelined,
//     bit-exact requantiser, collected in a double-buffered 64-column output
//     tile (stored pre-rotated to the destination byte alignment), and written
//     back row by row with AXI bursts and byte strobes while the array keeps
//     computing.
//
// CPU interface (CUSTOM-0, blocking until NPU_done)
//   funct3 0 : COMPUTE  NPU_out = rs1 + rs2 + funct7        (platform test)
//   funct3 1 : AXI_RD   NPU_out = mem32[rs1]                (debug, idle only)
//   funct3 2 : AXI_WR   mem32[rs1] = rs2                    (debug, idle only)
//   funct3 3 : CFG      reg[funct7] = rs1, reg[funct7+1] = rs2
//                         0 X  1 W  2 B  3 Y  4 M  5 K  6 N  7 in_off
//                         8 out_off  9 mult  10 shift  11 act_min
//                         12 act_max 13 flags(bit0 = has_bias)  14 w_off
//                         16 EW_A 17 EW_B 18 EW_Y 19 EW_R 20 EW_D
//                         21 EW_CTRL {mode_b[9:8], mode_a[5:4], op[2:0]}
//                         22 o1 23 o2 24 ls 25 m1 26 sh1 27 m2 28 sh2
//                         29 mo 30 sho 31 oo 32 amin 33 amax  (see ew_unit.v)
//                         34 CP_SRC 35 CP_DST 36 words 37 rows 38 planes
//                         39 sstride 40 dstride 41 splane 42 dplane (cp_unit.v)
//                         43 EW_YSTRIDE (0 = D); EW_CTRL bit 3 = transposed A
//   funct3 4 : START    launch a matrix-multiply run (returns immediately)
//   funct3 5 : WAIT     block until all runs are finished, NPU_out = cycles
//   funct3 6 : EW_START launch an elementwise / row-sum run
//   funct3 7 : CP_START launch a strided word copy (cp_unit)
//////////////////////////////////////////////////////////////////////////////////
module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // AXI4 Master Interface (M_AXI) //
    // AW Channel
    output [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output M_AXI_WLAST,
    output M_AXI_WVALID,
    input M_AXI_WREADY,

    // B Channel
    input [1:0] M_AXI_BRESP,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    output [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output M_AXI_ARVALID,
    input M_AXI_ARREADY,

    // R Channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    localparam NPE      = 128;
    localparam WF_DEPTH = 256;      // weight FIFO depth (32-bit words)

    // ------------------------------------------------------------------
    // fixed AXI attributes
    // ------------------------------------------------------------------
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_BREADY  = 1'b1;

    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    // ------------------------------------------------------------------
    // configuration registers
    // ------------------------------------------------------------------
    reg [31:0] c_x, c_w, c_b, c_y;
    reg [ 7:0] c_m;
    reg [11:0] c_k, c_n;
    reg [31:0] c_inoff, c_outoff, c_mult, c_shift, c_amin, c_amax, c_woff;
    reg        c_hasb;
    // elementwise unit configuration
    reg [31:0] e_a, e_b, e_y;
    reg [11:0] e_rows, e_cols;
    reg [ 9:0] e_ctrl;
    reg [31:0] k_src, k_dst, k_ss, k_ds, k_sp, k_dp;     // copy unit
    reg [15:0] k_words, k_rows, k_planes;
    reg [15:0] e_ystr;                                  // EW output row stride
    reg [31:0] e_o1, e_o2, e_ls, e_m1, e_sh1, e_m2, e_sh2, e_mo, e_sho, e_oo, e_amin, e_amax;

    task cfg_wr(input [5:0] idx, input [31:0] v);
        case (idx)
            6'd0:  c_x      <= v;
            6'd1:  c_w      <= v;
            6'd2:  c_b      <= v;
            6'd3:  c_y      <= v;
            6'd4:  c_m      <= v[7:0];
            6'd5:  c_k      <= v[11:0];
            6'd6:  c_n      <= v[11:0];
            6'd7:  c_inoff  <= v;
            6'd8:  c_outoff <= v;
            6'd9:  c_mult   <= v;
            6'd10: c_shift  <= v;
            6'd11: c_amin   <= v;
            6'd12: c_amax   <= v;
            6'd13: c_hasb   <= v[0];
            6'd14: c_woff   <= v;
            6'd16: e_a      <= v;
            6'd17: e_b      <= v;
            6'd18: e_y      <= v;
            6'd19: e_rows   <= v[11:0];
            6'd20: e_cols   <= v[11:0];
            6'd21: e_ctrl   <= v[9:0];
            6'd22: e_o1     <= v;
            6'd23: e_o2     <= v;
            6'd24: e_ls     <= v;
            6'd25: e_m1     <= v;
            6'd26: e_sh1    <= v;
            6'd27: e_m2     <= v;
            6'd28: e_sh2    <= v;
            6'd29: e_mo     <= v;
            6'd30: e_sho    <= v;
            6'd31: e_oo     <= v;
            6'd32: e_amin   <= v;
            6'd33: e_amax   <= v;
            6'd34: k_src    <= v;
            6'd35: k_dst    <= v;
            6'd36: k_words  <= v[15:0];
            6'd37: k_rows   <= v[15:0];
            6'd38: k_planes <= v[15:0];
            6'd39: k_ss     <= v;
            6'd40: k_ds     <= v;
            6'd41: k_sp     <= v;
            6'd42: k_dp     <= v;
            6'd43: e_ystr   <= v[15:0];
            default: ;
        endcase
    endtask

    // derived values (config is static while a run is in flight, and several
    // instructions separate the last CFG from START, so these settle in time)
    wire [ 9:0] kwo   = c_k[11:2] + {9'd0, (c_k[1:0] != 2'd0)};   // ceil(K/4)
    wire [ 2:0] k_lvb = {1'b0, c_k[1:0] - 2'd1} + 3'd1;           // valid bytes in last X word
    reg  [22:0] nk_r;                                             // N*K
    reg  [20:0] wraw_r;                                           // raw words of W
    reg  [20:0] wout_r;                                           // aligned words of W
    reg  [ 5:0] nblocks_r;
    reg  [31:0] kio_r, kconst_r;                                  // K*in_off*w_off
    wire [23:0] wraw_sum = {22'd0, c_w[1:0]} + {1'b0, nk_r} + 24'd3;
    wire [23:0] wout_sum = {1'b0, nk_r} + 24'd3;
    always @(posedge clk) begin
        nk_r      <= c_n * c_k;
        wraw_r    <= wraw_sum[22:2];
        wout_r    <= wout_sum[22:2];
        nblocks_r <= c_n[11:6] + {5'd0, (c_n[5:0] != 6'd0)};
        kio_r     <= $signed(c_inoff) * $signed(c_woff);
        kconst_r  <= $signed(kio_r) * $signed({20'd0, c_k});
    end

    // ------------------------------------------------------------------
    // command FSM
    // ------------------------------------------------------------------
    localparam F3_COMPUTE = 3'd0, F3_RD = 3'd1, F3_WR = 3'd2, F3_CFG = 3'd3,
               F3_START   = 3'd4, F3_WAIT = 3'd5, F3_EW = 3'd6, F3_CP = 3'd7;
    localparam CS_IDLE = 2'd0, CS_WAIT = 2'd1, CS_DBG = 2'd2;

    wire [2:0] f3 = funct3_i[2:0];
    wire [5:0] f7 = funct7_i[5:0];

    reg  [1:0]  cs;
    reg         running;
    reg         run_go;          // one-cycle pulse: (re)initialise the engines
    reg  [31:0] run_cycles;
    wire        run_finish;
    reg         dbg_go_rd, dbg_go_wr;
    reg         ew_go, ew_running;
    reg         cp_go, cp_sel;           // copy unit uses the elementwise AXI slot
    wire        ew_busy_u, cp_busy;
    wire        ew_busy = ew_busy_u | cp_busy;
    reg         ew_busy_d;
    wire        dbg_done;
    wire [31:0] dbg_rdata;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cs         <= CS_IDLE;
            NPU_out    <= 32'd0;
            NPU_done   <= 1'b0;
            running    <= 1'b0;
            run_go     <= 1'b0;
            run_cycles <= 32'd0;
            dbg_go_rd  <= 1'b0;
            dbg_go_wr  <= 1'b0;
            ew_go      <= 1'b0;
            ew_running <= 1'b0;
            ew_busy_d  <= 1'b0;
            cp_go      <= 1'b0;
            cp_sel     <= 1'b0;
            c_x <= 32'd0; c_w <= 32'd0; c_b <= 32'd0; c_y <= 32'd0;
            c_m <= 8'd1;  c_k <= 12'd4; c_n <= 12'd4;
            c_inoff <= 32'd0; c_outoff <= 32'd0; c_mult <= 32'd0; c_shift <= 32'd0;
            c_amin <= 32'hFFFF_FF80; c_amax <= 32'd127; c_hasb <= 1'b0; c_woff <= 32'd0;
            e_ystr <= 16'd0;
        end else begin
            NPU_done  <= 1'b0;
            run_go    <= 1'b0;
            dbg_go_rd <= 1'b0;
            dbg_go_wr <= 1'b0;
            ew_go     <= 1'b0;
            cp_go     <= 1'b0;
            ew_busy_d <= ew_busy;

            if (running || ew_running) run_cycles <= run_cycles + 32'd1;
            if (run_finish) running <= 1'b0;
            if (ew_busy_d && !ew_busy) ew_running <= 1'b0;   // falling edge of busy

            case (cs)
                CS_IDLE: if (NPU_start) begin
                    case (f3)
                        F3_COMPUTE: begin
                            NPU_out  <= rs1_i + rs2_i + funct7_i;
                            NPU_done <= 1'b1;
                        end
                        F3_CFG: begin
                            cfg_wr(f7, rs1_i);
                            cfg_wr(f7 + 6'd1, rs2_i);
                            NPU_out  <= 32'd0;
                            NPU_done <= 1'b1;
                        end
                        F3_START: begin
                            running    <= 1'b1;
                            run_go     <= 1'b1;
                            run_cycles <= 32'd0;
                            NPU_out    <= 32'd0;
                            NPU_done   <= 1'b1;
                        end
                        F3_EW: begin
                            ew_running <= 1'b1;
                            ew_go      <= 1'b1;
                            cp_sel     <= 1'b0;
                            run_cycles <= 32'd0;
                            NPU_out    <= 32'd0;
                            NPU_done   <= 1'b1;
                        end
                        F3_CP: begin
                            ew_running <= 1'b1;
                            cp_go      <= 1'b1;
                            cp_sel     <= 1'b1;
                            run_cycles <= 32'd0;
                            NPU_out    <= 32'd0;
                            NPU_done   <= 1'b1;
                        end
                        F3_WAIT: cs <= CS_WAIT;
                        F3_RD, F3_WR: begin
                            if (running || ew_running) begin
                                NPU_out  <= 32'hDEAD_BEEF;
                                NPU_done <= 1'b1;
                            end else begin
                                dbg_go_rd <= (f3 == F3_RD);
                                dbg_go_wr <= (f3 == F3_WR);
                                cs        <= CS_DBG;
                            end
                        end
                        default: begin
                            NPU_out  <= 32'd0;
                            NPU_done <= 1'b1;
                        end
                    endcase
                end
                CS_WAIT: if (!running && !ew_running) begin
                    NPU_out  <= run_cycles;
                    NPU_done <= 1'b1;
                    cs       <= CS_IDLE;
                end
                CS_DBG: if (dbg_done) begin
                    NPU_out  <= dbg_rdata;
                    NPU_done <= 1'b1;
                    cs       <= CS_IDLE;
                end
                default: cs <= CS_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------
    // debug single-word AXI access
    // ------------------------------------------------------------------
    reg        dbg_busy, dbg_is_wr;
    reg        dbg_arv, dbg_awv, dbg_wv;
    reg [31:0] dbg_addr, dbg_wd, dbg_rd;
    reg        dbg_done_r;
    assign dbg_done  = dbg_done_r;
    assign dbg_rdata = dbg_rd;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dbg_busy <= 1'b0; dbg_is_wr <= 1'b0;
            dbg_arv <= 1'b0; dbg_awv <= 1'b0; dbg_wv <= 1'b0;
            dbg_addr <= 32'd0; dbg_wd <= 32'd0; dbg_rd <= 32'd0;
            dbg_done_r <= 1'b0;
        end else begin
            dbg_done_r <= 1'b0;
            if (dbg_go_rd) begin
                dbg_busy <= 1'b1; dbg_is_wr <= 1'b0;
                dbg_addr <= rs1_i; dbg_arv <= 1'b1;
            end else if (dbg_go_wr) begin
                dbg_busy <= 1'b1; dbg_is_wr <= 1'b1;
                dbg_addr <= rs1_i; dbg_wd <= rs2_i;
                dbg_awv <= 1'b1; dbg_wv <= 1'b1;
            end else if (dbg_busy) begin
                if (!dbg_is_wr) begin
                    if (dbg_arv && M_AXI_ARREADY) dbg_arv <= 1'b0;
                    if (M_AXI_RVALID) begin
                        dbg_rd     <= M_AXI_RDATA;
                        dbg_busy   <= 1'b0;
                        dbg_done_r <= 1'b1;
                    end
                end else begin
                    if (dbg_awv && M_AXI_AWREADY) dbg_awv <= 1'b0;
                    if (dbg_wv  && M_AXI_WREADY)  dbg_wv  <= 1'b0;
                    if (M_AXI_BVALID) begin
                        dbg_rd     <= 32'd0;
                        dbg_busy   <= 1'b0;
                        dbg_done_r <= 1'b1;
                    end
                end
            end
        end
    end

    // ------------------------------------------------------------------
    // AXI read engine
    //   region 0 : bias, N aligned words (optional)
    //   region 1 : X, one sub-region per row (X + r*K, K bytes, any alignment)
    //   region 2 : W, N*K bytes from W (any alignment)
    // The request side and the receive side walk the same region sequence.
    // ------------------------------------------------------------------
    localparam RG_B = 2'd0, RG_X = 2'd1, RG_W = 2'd2, RG_DONE = 2'd3;

    reg  [ 1:0] rq_rg;  reg [ 6:0] rq_row; reg [31:0] rq_xa; reg [31:0] rq_addr; reg [20:0] rq_left;
    reg  [ 1:0] rv_rg;  reg [ 6:0] rv_row; reg [31:0] rv_xa; reg [20:0] rv_left;
    reg         ar_v;   reg [31:0] ar_a;   reg [ 7:0] ar_l;
    reg  [ 9:0] inflight, w_inflight;
    reg  [ 1:0] ar_out;        // AR bursts issued, RLAST not yet received
    reg  [ 8:0] wf_count;
    reg         al_flush;

    assign M_AXI_RREADY = dbg_busy | ew_running | ~al_flush;
    wire        rbeat   = M_AXI_RVALID && !dbg_busy && !ew_running && !al_flush;

    // raw words covering an X row that starts at byte offset o
    function [20:0] xrow_words(input [1:0] o);
        xrow_words = ({19'd0, o} + {9'd0, c_k} + 21'd3) >> 2;
    endfunction

    wire [31:0] rq_xa_nx = rq_xa + {20'd0, c_k};
    wire [31:0] rv_xa_nx = rv_xa + {20'd0, c_k};

    wire [10:0] to4k_r  = 11'd1024 - {1'b0, rq_addr[11:2]};
    wire [20:0] bl_a    = (rq_left < 21'd64) ? rq_left : 21'd64;
    wire [20:0] blen    = (bl_a > {10'd0, to4k_r}) ? {10'd0, to4k_r} : bl_a;
    wire [20:0] wf_need = {12'd0, wf_count} + {11'd0, w_inflight} + blen;
    wire [20:0] rd_need = {11'd0, inflight} + blen;
    // W: keep 4 words of slack. A beat leaves w_inflight one cycle before it
    // enters wf_count (aligner register), and an unaligned region emits one
    // extra flush word; without the slack the FIFO can overflow by a word.
    wire        rq_ok   = (rq_rg == RG_W) ? (wf_need <= WF_DEPTH - 4) : (rd_need <= 21'd128);
    // the NPU's SmartConnect port is configured for 2 outstanding reads/writes
    wire        rq_issue = running && !run_go && !ar_v && (rq_rg != RG_DONE) && rq_ok &&
                           (ar_out < 2'd2);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rq_rg <= RG_DONE; rv_rg <= RG_DONE; ar_v <= 1'b0;
            rq_row <= 7'd0; rv_row <= 7'd0; rq_xa <= 32'd0; rv_xa <= 32'd0;
            rq_addr <= 32'd0; rq_left <= 21'd0; rv_left <= 21'd0;
            ar_a <= 32'd0; ar_l <= 8'd0;
            inflight <= 10'd0; w_inflight <= 10'd0; ar_out <= 2'd0;
        end else if (run_go) begin
            ar_out <= 2'd0;
            rq_row <= 7'd0; rv_row <= 7'd0;
            rq_xa  <= c_x;  rv_xa  <= c_x;
            if (c_hasb) begin
                rq_rg <= RG_B; rq_addr <= c_b; rq_left <= {9'd0, c_n};
                rv_rg <= RG_B;                 rv_left <= {9'd0, c_n};
            end else begin
                rq_rg <= RG_X; rq_addr <= {c_x[31:2], 2'b00}; rq_left <= xrow_words(c_x[1:0]);
                rv_rg <= RG_X;                                rv_left <= xrow_words(c_x[1:0]);
            end
            ar_v       <= 1'b0;
            inflight   <= 10'd0;
            w_inflight <= 10'd0;
        end else begin
            // ---------------- request side ----------------
            if (ar_v && M_AXI_ARREADY) ar_v <= 1'b0;
            if (rq_issue) begin
                ar_v <= 1'b1;
                ar_a <= rq_addr;
                ar_l <= blen[7:0] - 8'd1;
                if (rq_left == blen) begin
                    case (rq_rg)
                        RG_B: begin
                            rq_rg <= RG_X; rq_addr <= {c_x[31:2], 2'b00};
                            rq_left <= xrow_words(c_x[1:0]);
                        end
                        RG_X: begin
                            if ({1'b0, rq_row} == c_m - 8'd1) begin
                                rq_rg <= RG_W; rq_addr <= {c_w[31:2], 2'b00}; rq_left <= wraw_r;
                            end else begin
                                rq_row  <= rq_row + 7'd1;
                                rq_xa   <= rq_xa_nx;
                                rq_addr <= {rq_xa_nx[31:2], 2'b00};
                                rq_left <= xrow_words(rq_xa_nx[1:0]);
                            end
                        end
                        default: rq_rg <= RG_DONE;
                    endcase
                end else begin
                    rq_addr <= rq_addr + {9'd0, blen, 2'b00};
                    rq_left <= rq_left - blen;
                end
            end

            inflight   <= inflight + (rq_issue ? blen[9:0] : 10'd0) - (rbeat ? 10'd1 : 10'd0);
            ar_out     <= ar_out + (rq_issue ? 2'd1 : 2'd0) - ((rbeat && M_AXI_RLAST) ? 2'd1 : 2'd0);
            w_inflight <= w_inflight
                        + ((rq_issue && rq_rg == RG_W) ? blen[9:0] : 10'd0)
                        - ((rbeat && rv_rg == RG_W) ? 10'd1 : 10'd0);

            // ---------------- receive side ----------------
            if (rbeat) begin
                if (rv_left == 21'd1) begin
                    case (rv_rg)
                        RG_B: begin rv_rg <= RG_X; rv_left <= xrow_words(c_x[1:0]); end
                        RG_X: begin
                            if ({1'b0, rv_row} == c_m - 8'd1) begin
                                rv_rg <= RG_W; rv_left <= wraw_r;
                            end else begin
                                rv_row  <= rv_row + 7'd1;
                                rv_xa   <= rv_xa_nx;
                                rv_left <= xrow_words(rv_xa_nx[1:0]);
                            end
                        end
                        default: rv_rg <= RG_DONE;
                    endcase
                end else begin
                    rv_left <= rv_left - 21'd1;
                end
            end
        end
    end

    // ---------------- bias buffer (<= 2048 x int32) ----------------
    (* ram_style = "block" *) reg [31:0] bias_mem [0:2047];
    reg [10:0] b_wa;
    always @(posedge clk) begin
        if (rbeat && rv_rg == RG_B) bias_mem[b_wa] <= M_AXI_RDATA;
    end
    always @(posedge clk) begin
        if (run_go) b_wa <= 11'd0;
        else if (rbeat && rv_rg == RG_B) b_wa <= b_wa + 11'd1;
    end

    // ---------------- byte aligner for X rows and the W stream ----------------
    // Region byte offset o != 0: aligned word j = {raw[j+1], raw[j]} >> 8*o.
    // If the region's last raw word still holds unsent bytes, one extra
    // "flush" word is emitted in the next cycle (RREADY is held low for it).
    reg         al_first;              // next X/W beat is the first of a region
    reg  [ 1:0] al_o;
    reg  [31:0] al_prev;
    reg         al_tx;                 // current region is X (1) or W (0)
    reg  [20:0] al_need;               // aligned words still to emit
    reg         em_v, em_x;
    reg  [31:0] em_d;

    wire        beat_al   = rbeat && (rv_rg == RG_X || rv_rg == RG_W);
    wire [ 1:0] reg_off   = (rv_rg == RG_X) ? rv_xa[1:0] : c_w[1:0];
    wire [ 1:0] cur_o     = al_first ? reg_off : al_o;
    wire        cur_x     = al_first ? (rv_rg == RG_X) : al_tx;
    wire [20:0] need_init = (rv_rg == RG_X) ? {11'd0, kwo} : wout_r;
    wire [20:0] need_cur  = al_first ? need_init : al_need;
    wire        emit_now  = beat_al && !(al_first && cur_o != 2'd0);
    wire [20:0] need_aft  = need_cur - (emit_now ? 21'd1 : 21'd0);
    wire [63:0] al_cat    = {M_AXI_RDATA, al_prev};
    reg  [31:0] al_shw;
    always @(*) begin
        case (cur_o)
            2'd0:    al_shw = M_AXI_RDATA;
            2'd1:    al_shw = al_cat[39: 8];
            2'd2:    al_shw = al_cat[47:16];
            default: al_shw = al_cat[55:24];
        endcase
    end
    reg [31:0] al_fw;
    always @(*) begin
        case (al_o)
            2'd0:    al_fw = al_prev;
            2'd1:    al_fw = {8'd0,  al_prev[31: 8]};
            2'd2:    al_fw = {16'd0, al_prev[31:16]};
            default: al_fw = {24'd0, al_prev[31:24]};
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            al_first <= 1'b1; al_flush <= 1'b0; al_o <= 2'd0; al_tx <= 1'b0;
            al_need <= 21'd0; al_prev <= 32'd0;
            em_v <= 1'b0; em_x <= 1'b0; em_d <= 32'd0;
        end else if (run_go) begin
            al_first <= 1'b1; al_flush <= 1'b0;
            em_v <= 1'b0;
        end else begin
            em_v <= 1'b0;
            if (al_flush) begin
                em_v     <= 1'b1;
                em_d     <= al_fw;
                em_x     <= al_tx;
                al_need  <= al_need - 21'd1;
                al_flush <= 1'b0;
            end else if (beat_al) begin
                if (al_first) begin
                    al_o  <= reg_off;
                    al_tx <= (rv_rg == RG_X);
                end
                al_prev <= M_AXI_RDATA;
                if (emit_now) begin
                    em_v <= 1'b1;
                    em_d <= al_shw;
                    em_x <= cur_x;
                end
                al_need <= need_aft;
                if (rv_left == 21'd1) begin
                    al_first <= 1'b1;
                    if (need_aft != 21'd0) al_flush <= 1'b1;
                end else begin
                    al_first <= 1'b0;
                end
            end
        end
    end

    // ---------------- X bank loader + row sums ----------------
    reg        xw_en;
    reg [ 6:0] xw_row;
    reg [ 8:0] xw_addr;
    reg [31:0] xw_data;
    reg [ 6:0] lx_row;
    reg [ 9:0] lx_j;
    wire       lx_last = (lx_j == kwo - 10'd1);
    wire       x_em    = em_v && em_x;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) xw_en <= 1'b0;
        else        xw_en <= x_em && !run_go;
    end
    always @(posedge clk) begin
        xw_row  <= lx_row;
        xw_addr <= lx_j[8:0];
        xw_data <= em_d;
        if (run_go) begin
            lx_row <= 7'd0; lx_j <= 10'd0;
        end else if (x_em) begin
            if (lx_last) begin
                lx_j   <= 10'd0;
                lx_row <= lx_row + 7'd1;
            end else begin
                lx_j <= lx_j + 10'd1;
            end
        end
    end

    // sum of the valid bytes of this X word
    wire [ 2:0] em_vb = lx_last ? k_lvb : 3'd4;
    wire signed [9:0] xb0 = {{2{em_d[ 7]}}, em_d[ 7: 0]};
    wire signed [9:0] xb1 = (em_vb > 3'd1) ? {{2{em_d[15]}}, em_d[15: 8]} : 10'sd0;
    wire signed [9:0] xb2 = (em_vb > 3'd2) ? {{2{em_d[23]}}, em_d[23:16]} : 10'sd0;
    wire signed [9:0] xb3 = (em_vb > 3'd3) ? {{2{em_d[31]}}, em_d[31:24]} : 10'sd0;
    wire signed [31:0] xs4 = {{22{xb0[9]}}, xb0} + {{22{xb1[9]}}, xb1} +
                             {{22{xb2[9]}}, xb2} + {{22{xb3[9]}}, xb3};

    reg  signed [31:0] rs_acc;
    wire signed [31:0] rs_nx = ((lx_j == 10'd0) ? 32'sd0 : rs_acc) + xs4;
    reg                rsA_v, rsB_v;
    reg         [31:0] rsA, rsB;
    reg         [ 6:0] rsA_row, rsB_row;
    reg         [ 7:0] x_rows_done;
    reg         [ 1:0] x_ld_d;
    (* ram_style = "distributed" *) reg [31:0] rowc_mem [0:127];

    always @(posedge clk) begin
        if (x_em) rs_acc <= rs_nx;
        rsA     <= rs_nx;
        rsA_row <= lx_row;
        rsB     <= $signed(c_woff) * $signed(rsA);
        rsB_row <= rsA_row;
        if (rsB_v) rowc_mem[rsB_row] <= rsB + kconst_r;
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rsA_v <= 1'b0; rsB_v <= 1'b0; x_rows_done <= 8'd0; x_ld_d <= 2'b00;
        end else if (run_go) begin
            rsA_v <= 1'b0; rsB_v <= 1'b0; x_rows_done <= 8'd0; x_ld_d <= 2'b00;
        end else begin
            rsA_v <= x_em && lx_last;
            rsB_v <= rsA_v;
            if (rsB_v) x_rows_done <= x_rows_done + 8'd1;
            x_ld_d <= {x_ld_d[0], (x_rows_done == c_m)};
        end
    end
    wire x_loaded = x_ld_d[1];

    // ---------------- weight FIFO (first-word fall-through) ----------------
    (* ram_style = "distributed" *) reg [31:0] wf_mem [0:WF_DEPTH-1];
    reg  [7:0]  wf_wp, wf_rp;
    wire        wf_push = em_v && !em_x;
    wire        wf_pop;
    wire [31:0] wf_head = wf_mem[wf_rp];
    always @(posedge clk) begin
        if (wf_push) wf_mem[wf_wp] <= em_d;
    end
`ifdef VERILATOR
    always @(posedge clk) begin
        if (wf_push && !wf_pop && wf_count >= WF_DEPTH)
            $fatal(1, "ASSERT: weight FIFO overflow (count=%0d)", wf_count);
    end
`endif
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wf_wp <= 8'd0; wf_rp <= 8'd0; wf_count <= 9'd0;
        end else if (run_go) begin
            wf_wp <= 8'd0; wf_rp <= 8'd0; wf_count <= 9'd0;
        end else begin
            if (wf_push) wf_wp <= wf_wp + 8'd1;
            if (wf_pop)  wf_rp <= wf_rp + 8'd1;
            wf_count <= wf_count + (wf_push ? 9'd1 : 9'd0) - (wf_pop ? 9'd1 : 9'd0);
        end
    end

    // ------------------------------------------------------------------
    // issue unit : feeds the systolic array head, one k per cycle
    //
    // Pair mode (K % 4 == 0): every W column starts on an aligned stream word,
    // so a loader copies the W stream column by column into ping-pong column
    // buffers (bank b: cb0 = even column n, cb1 = odd column n+1) and the
    // issuer sends both columns' byte k in one packed word per cycle
    // (w1 * 2^16 + w0), i.e. two columns per pass.  The last column of an odd
    // N goes alone (w1 = 0).
    // Single mode (K % 4 != 0): one W byte per cycle straight from the FIFO.
    // ------------------------------------------------------------------
    localparam [8:0] MG1 = 9'd140;   // single: >= NPE + 12
    localparam [8:0] MG2 = 9'd272;   // pair  : >= 2*NPE + 16 (two drain passes)

    wire        pm = (c_k[1:0] == 2'd0);
    wire [ 9:0] kw = c_k[11:2];                 // words per column (pair mode)

    reg        is_act, is_fin;
    reg [11:0] is_n, is_k;
    reg [ 1:0] wbi;                      // byte index inside the FIFO head word
    reg [ 8:0] gap;
    reg [ 5:0] blocks_written;
    reg        is_b;                     // column-buffer bank being issued

    // ---------------- column buffers (pair mode) ----------------
    (* ram_style = "block" *) reg [31:0] cb0 [0:1023];
    (* ram_style = "block" *) reg [31:0] cb1 [0:1023];
    reg        ld_b, ld_c, ld_done;
    reg [ 8:0] ld_i;
    reg [11:0] ld_n;
    reg [ 1:0] cb_full;
    reg        cb_rel;                   // release bank ~is_b (one cycle late)

    wire [12:0] ld_n1   = {1'b0, ld_n} + 13'd1;
    wire        ld_two  = (ld_n1 < {1'b0, c_n});
    wire        ld_pop  = running && !run_go && pm && !ld_done &&
                          (wf_count != 9'd0) && !cb_full[ld_b];
    wire        ld_endc = ({1'b0, ld_i} == kw - 10'd1);
    wire [12:0] ld_nx   = {1'b0, ld_n} + (ld_two ? 13'd2 : 13'd1);

    always @(posedge clk) begin
        if (ld_pop && !ld_c) cb0[{ld_b, ld_i}] <= wf_head;
        if (ld_pop &&  ld_c) cb1[{ld_b, ld_i}] <= wf_head;
    end

    wire [12:0] is_n1    = {1'b0, is_n} + 13'd1;
    wire        grp_two  = pm && (is_n1 < {1'b0, c_n});
    wire [12:0] is_nx    = {1'b0, is_n} + (grp_two ? 13'd2 : 13'd1);

    wire        is_kl   = (is_k == c_k - 12'd1);
    wire [ 5:0] is_blk  = is_n[11:6];
    wire        blk_ok  = (is_k != 12'd0) || (is_n[5:0] != 6'd0) || (is_blk < 6'd2) ||
                          ({1'b0, blocks_written} + 7'd1 >= {1'b0, is_blk});
    wire        src_ok  = pm ? cb_full[is_b] : (wf_count != 9'd0);
    wire [ 8:0] mg      = pm ? MG2 : MG1;
    wire        can_issue = is_act && src_ok && !(is_kl && gap < mg) && blk_ok;
    reg  [ 7:0] wbyte;
    always @(*) begin
        case (wbi)
            2'd0:    wbyte = wf_head[ 7: 0];
            2'd1:    wbyte = wf_head[15: 8];
            2'd2:    wbyte = wf_head[23:16];
            default: wbyte = wf_head[31:24];
        endcase
    end
    assign wf_pop = pm ? ld_pop : (can_issue && (wbi == 2'd3));

    // loader / column-buffer bookkeeping
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ld_b <= 1'b0; ld_c <= 1'b0; ld_done <= 1'b0; ld_i <= 9'd0; ld_n <= 12'd0;
            cb_full <= 2'b00; cb_rel <= 1'b0;
        end else if (run_go) begin
            ld_b <= 1'b0; ld_c <= 1'b0; ld_done <= 1'b0; ld_i <= 9'd0; ld_n <= 12'd0;
            cb_full <= 2'b00; cb_rel <= 1'b0;
        end else begin
            cb_rel <= pm && can_issue && is_kl;
            if (ld_pop) begin
                if (ld_endc) begin
                    ld_i <= 9'd0;
                    if (!ld_c && ld_two) begin
                        ld_c <= 1'b1;
                    end else begin
                        ld_c <= 1'b0;
                        ld_b <= ~ld_b;
                        ld_n <= ld_nx[11:0];
                        if (ld_nx >= {1'b0, c_n}) ld_done <= 1'b1;
                    end
                end else begin
                    ld_i <= ld_i + 9'd1;
                end
            end
            // set (bank filled) / clear (bank issued: is_b already toggled)
            cb_full <= (cb_full
                        | ((ld_pop && ld_endc && !(!ld_c && ld_two)) ? (2'b01 << ld_b) : 2'b00))
                       & ~(cb_rel ? (2'b01 << ~is_b) : 2'b00);
        end
    end

    // column-buffer read (one cycle) for the issued k
    reg [31:0] cb0_rd, cb1_rd;
    always @(posedge clk) begin
        cb0_rd <= cb0[{is_b, is_k[10:2]}];
        cb1_rd <= cb1[{is_b, is_k[10:2]}];
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            is_act <= 1'b0; is_fin <= 1'b0; is_b <= 1'b0;
            is_n <= 12'd0; is_k <= 12'd0; wbi <= 2'd0; gap <= 9'h1FF;
        end else if (run_go) begin
            is_act <= 1'b0; is_fin <= 1'b0; is_b <= 1'b0;
            is_n <= 12'd0; is_k <= 12'd0; wbi <= 2'd0; gap <= 9'h1FF;
        end else begin
            if (running && x_loaded && !is_act && !is_fin) is_act <= 1'b1;

            if (can_issue && is_kl)  gap <= 9'd0;
            else if (gap != 9'h1FF)  gap <= gap + 9'd1;

            if (can_issue) begin
                wbi <= wbi + 2'd1;
                if (is_kl) begin
                    is_k <= 12'd0;
                    is_n <= is_nx[11:0];
                    if (pm) is_b <= ~is_b;
                    if (is_nx >= {1'b0, c_n}) begin
                        is_act <= 1'b0;
                        is_fin <= 1'b1;
                    end
                end else begin
                    is_k <= is_k + 12'd1;
                end
            end
        end
    end

    // ---------------- stage P : weight bytes of the issued k ----------------
    reg        p_vld, p_first, p_last, p_two, p_pm;
    reg [10:0] p_ka;
    reg [ 7:0] p_wb;
    reg [11:0] p_n;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) p_vld <= 1'b0;
        else        p_vld <= can_issue && !run_go;
    end
    always @(posedge clk) begin
        p_first <= (is_k == 12'd0);
        p_last  <= is_kl;
        p_two   <= grp_two;
        p_pm    <= pm;
        p_ka    <= is_k[10:0];
        p_wb    <= wbyte;
        p_n     <= is_n;
    end
    function [7:0] bsel(input [31:0] w, input [1:0] s);
        case (s)
            2'd0:    bsel = w[ 7: 0];
            2'd1:    bsel = w[15: 8];
            2'd2:    bsel = w[23:16];
            default: bsel = w[31:24];
        endcase
    endfunction
    wire [7:0] p_b0 = p_pm ? bsel(cb0_rd, p_ka[1:0]) : p_wb;
    wire [7:0] p_b1 = p_two ? bsel(cb1_rd, p_ka[1:0]) : 8'd0;

    // head registers (input of PE 0): packed w1 * 2^16 + w0
    reg [24:0] h_w;
    reg [10:0] h_ka;
    reg        h_vld, h_first, h_last;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            h_vld <= 1'b0; h_first <= 1'b0; h_last <= 1'b0;
        end else begin
            h_vld   <= p_vld && !run_go;
            h_first <= p_first;
            h_last  <= p_last;
        end
    end
    always @(posedge clk) begin
        h_w  <= {p_b1[7], p_b1, 16'd0} + {{17{p_b0[7]}}, p_b0};
        h_ka <= p_ka;
    end

    // ---------------- column constant: cc[n] = B[n] + in_off * sum_k W[n][k] ----------------
    reg  signed [31:0] wsum0, wsum1;
    wire signed [31:0] wsum0_nx = (p_first ? 32'sd0 : wsum0) + {{24{p_b0[7]}}, p_b0};
    wire signed [31:0] wsum1_nx = (p_first ? 32'sd0 : wsum1) + {{24{p_b1[7]}}, p_b1};
    wire        p_end = p_vld && p_last;
    reg         cc2_pend;
    reg  [31:0] cc2_ws;
    reg  [11:0] cc2_n;
    reg         ccA_v, ccB_v;
    reg  [31:0] wsA, prodB, bias_q;
    reg  [11:0] ccA_n;
    reg  [31:0] ccf [0:3];
    reg  [ 1:0] ccf_wp, ccf_rp;

    always @(posedge clk) begin
        if (p_vld) begin
            wsum0 <= wsum0_nx;
            wsum1 <= wsum1_nx;
        end
        cc2_ws <= wsum1_nx;
        cc2_n  <= p_n + 12'd1;
        wsA    <= p_end ? wsum0_nx : cc2_ws;
        ccA_n  <= p_end ? p_n : cc2_n;
        prodB  <= $signed(c_inoff) * $signed(wsA);
        bias_q <= bias_mem[ccA_n[10:0]];
        if (ccB_v) ccf[ccf_wp] <= (c_hasb ? bias_q : 32'd0) + prodB;
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cc2_pend <= 1'b0; ccA_v <= 1'b0; ccB_v <= 1'b0; ccf_wp <= 2'd0;
        end else if (run_go) begin
            cc2_pend <= 1'b0; ccA_v <= 1'b0; ccB_v <= 1'b0; ccf_wp <= 2'd0;
        end else begin
            cc2_pend <= p_end && p_two;
            ccA_v    <= p_end || cc2_pend;
            ccB_v    <= ccA_v;
            if (ccB_v) ccf_wp <= ccf_wp + 2'd1;
        end
    end

    // ------------------------------------------------------------------
    // systolic array
    // ------------------------------------------------------------------
    wire [24:0] ch_w  [0:NPE];
    wire [10:0] ch_ka [0:NPE];
    wire        ch_vld[0:NPE];
    wire        ch_fst[0:NPE];
    wire        ch_lst[0:NPE];
    wire [31:0] sh    [0:NPE];
    wire [31:0] sh1   [0:NPE];
    wire        cap   [0:NPE-1];

    assign ch_w[0]   = h_w;
    assign ch_ka[0]  = h_ka;
    assign ch_vld[0] = h_vld;
    assign ch_fst[0] = h_first;
    assign ch_lst[0] = h_last;
    // the odd-column chain follows the even one: after NPE shifts of sh[0]
    // the odd column's row 0 arrives at sh[0]
    assign sh[NPE]   = sh1[0];
    assign sh1[NPE]  = 32'd0;

    (* max_fanout = 32 *) reg par_load;

    genvar g;
    generate
        for (g = 0; g < NPE; g = g + 1) begin : pe
            fc_pe u_pe (
                .clk      (clk),
                .rst_n    (rst_n),
                .in_w     (ch_w[g]),
                .in_ka    (ch_ka[g]),
                .in_vld   (ch_vld[g]),
                .in_first (ch_fst[g]),
                .in_last  (ch_lst[g]),
                .out_w    (ch_w[g+1]),
                .out_ka   (ch_ka[g+1]),
                .out_vld  (ch_vld[g+1]),
                .out_first(ch_fst[g+1]),
                .out_last (ch_lst[g+1]),
                .ld_en    (xw_en && (xw_row == g)),
                .ld_addr  (xw_addr),
                .ld_data  (xw_data),
                .par_load (par_load),
                .sh_in0   (sh[g+1]),
                .sh_in1   (sh1[g+1]),
                .sh_out0  (sh[g]),
                .sh_out1  (sh1[g]),
                .cap_o    (cap[g])
            );
        end
    endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) par_load <= 1'b0;
        else        par_load <= cap[NPE-1];
    end

    // ---------------- drain ----------------
    // After par_load, sh[0] carries rows 0..NPE-1 of the even column, then
    // rows 0..NPE-1 of the odd column.  dr_cnt counts those 2*NPE slots; the
    // first M of each half are real rows.
    reg        dr_act, dr_two;
    reg [ 8:0] dr_cnt;
    reg [11:0] dr_n;                     // first column of the group
    reg [31:0] dr_cc0, dr_cc1;
    wire [12:0] dr_n1  = {1'b0, dr_n} + 13'd1;
    wire        dr_ph0 = dr_act && (dr_cnt < {1'b0, c_m});
    wire        dr_ph1 = dr_act && dr_two && (dr_cnt >= NPE) &&
                         (dr_cnt < NPE + {1'b0, c_m});
    wire        dr_ov  = dr_ph0 || dr_ph1;
    wire [ 8:0] dr_r9  = dr_ph1 ? (dr_cnt - NPE) : dr_cnt;
    wire [ 6:0] dr_row = dr_r9[6:0];
    wire [11:0] dr_on  = dr_ph1 ? dr_n1[11:0] : dr_n;
    wire [31:0] dr_cc  = dr_ph1 ? dr_cc1 : dr_cc0;
    wire        dr_end = dr_two ? (dr_cnt == NPE + {1'b0, c_m} - 9'd1)
                                : (dr_cnt == {1'b0, c_m} - 9'd1);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dr_act <= 1'b0; dr_two <= 1'b0; dr_cnt <= 9'd0; dr_n <= 12'd0; ccf_rp <= 2'd0;
        end else if (run_go) begin
            dr_act <= 1'b0; dr_two <= 1'b0; dr_cnt <= 9'd0; dr_n <= 12'd0; ccf_rp <= 2'd0;
        end else if (par_load) begin
            dr_act <= 1'b1;
            dr_cnt <= 9'd0;
            dr_two <= pm && (dr_n1 < {1'b0, c_n});
            ccf_rp <= ccf_rp + ((pm && (dr_n1 < {1'b0, c_n})) ? 2'd2 : 2'd1);
        end else if (dr_act) begin
            dr_cnt <= dr_cnt + 9'd1;
            if (dr_end) begin
                dr_act <= 1'b0;
                dr_n   <= dr_n + (dr_two ? 12'd2 : 12'd1);
            end
        end
    end
    always @(posedge clk) begin
        if (par_load) begin
            dr_cc0 <= ccf[ccf_rp];
            dr_cc1 <= ccf[ccf_rp + 2'd1];
        end
    end

    // destination byte offset of (row, tile column 0): (Y + row*N) mod 4
    wire [ 3:0] dr_rn   = dr_row[1:0] * c_n[1:0];
    wire [ 1:0] dr_off  = c_y[1:0] + dr_rn[1:0];
    wire        dr_blk_last = ({1'b0, dr_row} == c_m - 8'd1) &&
                              ((dr_on[5:0] == 6'd63) || (dr_on == c_n - 12'd1));
    // tag = {off[1:0], blk_last, blk[5:0], buf, col[5:0], row[6:0]}
    wire [22:0] dr_tag  = {dr_off, dr_blk_last, dr_on[11:6], dr_on[6], dr_on[5:0], dr_row};

    // register requantiser inputs (adds the row constant)
    reg         rqi_v;
    reg  [31:0] rqi_acc, rqi_cc;
    reg  [22:0] rqi_tag;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) rqi_v <= 1'b0;
        else        rqi_v <= dr_ov && !run_go;
    end
    always @(posedge clk) begin
        rqi_acc <= sh[0];
        rqi_cc  <= dr_cc + rowc_mem[dr_row];
        rqi_tag <= dr_tag;
    end

    // ---------------- requantiser ----------------
    wire        rq_v;
    wire [ 7:0] rq_q;
    wire [22:0] rq_tag;

    fc_requant #(.TAGW(23)) u_rq (
        .clk    (clk),
        .rst_n  (rst_n),
        .i_v    (rqi_v),
        .i_acc  (rqi_acc),
        .i_cc   (rqi_cc),
        .i_tag  (rqi_tag),
        .mult   (c_mult),
        .shift  (c_shift),
        .out_off(c_outoff),
        .act_min(c_amin),
        .act_max(c_amax),
        .o_v    (rq_v),
        .o_q    (rq_q),
        .o_tag  (rq_tag),
        .o_raw  ()
    );

    wire [1:0] o_off      = rq_tag[22:21];
    wire       o_blk_last = rq_tag[20];
    wire [5:0] o_blk      = rq_tag[19:14];
    wire       o_buf      = rq_tag[13];
    wire [5:0] o_col      = rq_tag[12:7];
    wire [6:0] o_row      = rq_tag[6:0];
    wire [6:0] o_pos      = {1'b0, o_col} + {5'd0, o_off};   // byte position in the row slot

    // ---------------- output tile buffer: 2 x 128 rows x 32 words ----------------
    (* ram_style = "block" *) reg [31:0] obuf [0:8191];
    wire [12:0] ob_wa = {o_buf, o_row, o_pos[6:2]};
    wire [ 3:0] ob_we = rq_v ? (4'b0001 << o_pos[1:0]) : 4'b0000;
    wire [31:0] ob_wd = {4{rq_q}};
    wire [12:0] ob_ra;
    reg  [31:0] ob_rd;
    integer bi;
    always @(posedge clk) begin
        for (bi = 0; bi < 4; bi = bi + 1)
            if (ob_we[bi]) obuf[ob_wa][bi*8 +: 8] <= ob_wd[bi*8 +: 8];
        ob_rd <= obuf[ob_ra];
    end

    // ------------------------------------------------------------------
    // AXI write engine : one 64-column tile = M row segments
    // ------------------------------------------------------------------
    localparam WS_IDLE = 3'd0, WS_ROW = 3'd1, WS_AW = 3'd2, WS_RD = 3'd3, WS_W = 3'd4;
    reg [ 2:0] ws;
    reg        wr_buf;
    reg [ 1:0] blk_full;
    reg [ 5:0] blk_idx0, blk_idx1;
    reg [ 6:0] wr_row;
    reg [ 4:0] wr_j;
    reg [ 4:0] row_words, row_left, beat_left;
    reg [ 1:0] row_o;
    reg [ 6:0] tile_bw;
    reg [31:0] wr_addr, row_base;
    reg [ 7:0] b_pend;
    reg        aw_v, w_v, w_last_r;
    reg [ 3:0] w_strb_r;
    reg [31:0] aw_a;
    reg [ 7:0] aw_l;

    assign ob_ra = {wr_buf, wr_row, wr_j};

    wire [ 5:0] cur_blk  = wr_buf ? blk_idx1 : blk_idx0;
    wire [11:0] n0       = {cur_blk, 6'd0};
    wire [11:0] n_rem    = c_n - n0;
    wire [ 6:0] tile_b   = (n_rem >= 12'd64) ? 7'd64 : n_rem[6:0];
    wire [10:0] to4k_w   = 11'd1024 - {1'b0, wr_addr[11:2]};
    wire [ 4:0] wbl      = ({6'd0, row_left} > to4k_w) ? to4k_w[4:0] : row_left;
    wire [ 7:0] rw_sum   = {6'd0, row_base[1:0]} + {1'b0, tile_bw} + 8'd3;
    wire [ 1:0] row_e    = row_o + tile_bw[1:0];
    wire [ 3:0] strb_f   = (wr_j == 5'd0) ? (4'b1111 << row_o) : 4'b1111;
    wire [ 3:0] strb_l   = (wr_j != row_words - 5'd1) ? 4'b1111 :
                           (row_e == 2'd0) ? 4'b1111 : ((4'b0001 << row_e) - 4'b0001);

    wire aw_fire = aw_v && M_AXI_AWREADY && !dbg_busy && !ew_running;
    wire bresp   = M_AXI_BVALID && !dbg_busy && !ew_running;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ws <= WS_IDLE; wr_buf <= 1'b0; blk_full <= 2'b00;
            blk_idx0 <= 6'd0; blk_idx1 <= 6'd0;
            wr_row <= 7'd0; wr_j <= 5'd0;
            row_words <= 5'd0; row_left <= 5'd0; beat_left <= 5'd0; row_o <= 2'd0;
            tile_bw <= 7'd0;
            wr_addr <= 32'd0; row_base <= 32'd0;
            b_pend <= 8'd0; blocks_written <= 6'd0;
            aw_v <= 1'b0; w_v <= 1'b0; w_last_r <= 1'b0; w_strb_r <= 4'b1111;
            aw_a <= 32'd0; aw_l <= 8'd0;
        end else if (run_go) begin
            ws <= WS_IDLE; wr_buf <= 1'b0; blk_full <= 2'b00;
            b_pend <= 8'd0; blocks_written <= 6'd0;
            aw_v <= 1'b0; w_v <= 1'b0;
        end else begin
            // tile completion from the requantiser
            if (rq_v && o_blk_last) begin
                if (o_buf) begin blk_full[1] <= 1'b1; blk_idx1 <= o_blk; end
                else       begin blk_full[0] <= 1'b1; blk_idx0 <= o_blk; end
            end

            b_pend <= b_pend + (aw_fire ? 8'd1 : 8'd0) - (bresp ? 8'd1 : 8'd0);

            case (ws)
                WS_IDLE: begin
                    if (blk_full[wr_buf]) begin
                        tile_bw  <= tile_b;
                        row_base <= c_y + {20'd0, n0};
                        wr_row   <= 7'd0;
                        ws       <= WS_ROW;
                    end
                end
                WS_ROW: begin           // set up one row segment
                    row_o     <= row_base[1:0];
                    row_words <= rw_sum[6:2];
                    row_left  <= rw_sum[6:2];
                    wr_addr   <= {row_base[31:2], 2'b00};
                    wr_j      <= 5'd0;
                    ws        <= WS_AW;
                end
                WS_AW: begin
                    if (!aw_v && b_pend < 8'd2) begin
                        aw_v      <= 1'b1;
                        aw_a      <= wr_addr;
                        aw_l      <= {3'd0, wbl} - 8'd1;
                        beat_left <= wbl;
                    end else if (aw_fire) begin
                        aw_v <= 1'b0;
                        ws   <= WS_RD;
                    end
                end
                WS_RD: begin
                    w_v      <= 1'b1;
                    w_last_r <= (beat_left == 5'd1);
                    w_strb_r <= strb_f & strb_l;
                    ws       <= WS_W;
                end
                WS_W: begin
                    if (M_AXI_WREADY && !dbg_busy && !ew_running) begin
                        w_v       <= 1'b0;
                        wr_j      <= wr_j + 5'd1;
                        wr_addr   <= wr_addr + 32'd4;
                        row_left  <= row_left - 5'd1;
                        beat_left <= beat_left - 5'd1;
                        if (beat_left == 5'd1) begin
                            if (row_left == 5'd1) begin
                                if ({1'b0, wr_row} == c_m - 8'd1) begin
                                    if (wr_buf) blk_full[1] <= 1'b0;
                                    else        blk_full[0] <= 1'b0;
                                    wr_buf         <= ~wr_buf;
                                    blocks_written <= blocks_written + 6'd1;
                                    ws             <= WS_IDLE;
                                end else begin
                                    wr_row   <= wr_row + 7'd1;
                                    row_base <= row_base + {20'd0, c_n};
                                    ws       <= WS_ROW;
                                end
                            end else begin
                                ws <= WS_AW;     // 4 KB split inside a row
                            end
                        end else begin
                            ws <= WS_RD;
                        end
                    end
                end
                default: ws <= WS_IDLE;
            endcase
        end
    end

    assign run_finish = running && !run_go && is_fin && !dr_act &&
                        (blocks_written == nblocks_r) && (ws == WS_IDLE) &&
                        (b_pend == 8'd0) && !aw_fire;

    // ------------------------------------------------------------------
    // elementwise / row-sum unit
    // ------------------------------------------------------------------
    wire        u_arv, u_awv, u_wv, u_wlast;
    wire [31:0] u_ara, u_awa, u_wd;
    wire [ 7:0] u_arl, u_awl;
    wire [ 3:0] u_ws;
    wire        k_arv, k_awv, k_wv, k_wlast;
    wire [31:0] k_ara, k_awa, k_wd;
    wire [ 7:0] k_arl, k_awl;
    wire [ 3:0] k_ws;
    wire        e_arv   = cp_sel ? k_arv   : u_arv;
    wire        e_awv   = cp_sel ? k_awv   : u_awv;
    wire        e_wv    = cp_sel ? k_wv    : u_wv;
    wire        e_wlast = cp_sel ? k_wlast : u_wlast;
    wire [31:0] e_ara   = cp_sel ? k_ara   : u_ara;
    wire [31:0] e_awa   = cp_sel ? k_awa   : u_awa;
    wire [31:0] e_wd    = cp_sel ? k_wd    : u_wd;
    wire [ 7:0] e_arl   = cp_sel ? k_arl   : u_arl;
    wire [ 7:0] e_awl   = cp_sel ? k_awl   : u_awl;
    wire [ 3:0] e_ws    = cp_sel ? k_ws    : u_ws;
    wire        ew_ch   = ew_running && !cp_sel;
    wire        cp_ch   = ew_running &&  cp_sel;

    cp_unit u_cp (
        .clk    (clk),
        .rst_n  (rst_n),
        .go     (cp_go),
        .busy   (cp_busy),
        .src (k_src), .dst (k_dst), .words (k_words), .rows (k_rows), .planes (k_planes),
        .sstride (k_ss), .dstride (k_ds), .splane (k_sp), .dplane (k_dp),
        .arvalid(k_arv), .araddr(k_ara), .arlen(k_arl), .arready(M_AXI_ARREADY && cp_ch),
        .rvalid (M_AXI_RVALID && cp_ch), .rdata(M_AXI_RDATA), .rlast(M_AXI_RLAST),
        .awvalid(k_awv), .awaddr(k_awa), .awlen(k_awl), .awready(M_AXI_AWREADY && cp_ch),
        .wvalid (k_wv), .wdata(k_wd), .wstrb(k_ws), .wlast(k_wlast),
        .wready (M_AXI_WREADY && cp_ch),
        .bvalid (M_AXI_BVALID && cp_ch)
    );

    ew_unit u_ew (
        .clk    (clk),
        .rst_n  (rst_n),
        .go     (ew_go),
        .busy   (ew_busy_u),
        .a_addr (e_a),
        .b_addr (e_b),
        .y_addr (e_y),
        .rows   (e_rows),
        .cols   (e_cols),
        .op     (e_ctrl[2:0]),
        .mode_a (e_ctrl[5:4]),
        .mode_b (e_ctrl[9:8]),
        .a_trn  (e_ctrl[3]),
        .y_stride (e_ystr),
        .o1 (e_o1), .o2 (e_o2), .ls (e_ls), .m1 (e_m1), .sh1 (e_sh1),
        .m2 (e_m2), .sh2 (e_sh2), .mo (e_mo), .sho (e_sho), .oo (e_oo),
        .amin (e_amin), .amax (e_amax),
        .arvalid(u_arv), .araddr(u_ara), .arlen(u_arl), .arready(M_AXI_ARREADY && ew_ch),
        .rvalid (M_AXI_RVALID && ew_ch), .rdata(M_AXI_RDATA), .rlast(M_AXI_RLAST),
        .awvalid(u_awv), .awaddr(u_awa), .awlen(u_awl), .awready(M_AXI_AWREADY && ew_ch),
        .wvalid (u_wv), .wdata(u_wd), .wstrb(u_ws), .wlast(u_wlast),
        .wready (M_AXI_WREADY && ew_ch),
        .bvalid (M_AXI_BVALID && ew_ch)
    );

    // ------------------------------------------------------------------
    // AXI output muxing (debug port / elementwise unit / matmul engines)
    // ------------------------------------------------------------------
    assign M_AXI_ARVALID = dbg_busy ? dbg_arv  : ew_running ? e_arv  : ar_v;
    assign M_AXI_ARADDR  = dbg_busy ? dbg_addr : ew_running ? e_ara  : ar_a;
    assign M_AXI_ARLEN   = dbg_busy ? 8'd0     : ew_running ? e_arl  : ar_l;

    assign M_AXI_AWVALID = dbg_busy ? dbg_awv  : ew_running ? e_awv  : aw_v;
    assign M_AXI_AWADDR  = dbg_busy ? dbg_addr : ew_running ? e_awa  : aw_a;
    assign M_AXI_AWLEN   = dbg_busy ? 8'd0     : ew_running ? e_awl  : aw_l;

    assign M_AXI_WVALID  = dbg_busy ? dbg_wv   : ew_running ? e_wv   : w_v;
    assign M_AXI_WDATA   = dbg_busy ? dbg_wd   : ew_running ? e_wd   : ob_rd;
    assign M_AXI_WSTRB   = dbg_busy ? 4'b1111  : ew_running ? e_ws   : w_strb_r;
    assign M_AXI_WLAST   = dbg_busy ? 1'b1     : ew_running ? e_wlast : w_last_r;
endmodule
