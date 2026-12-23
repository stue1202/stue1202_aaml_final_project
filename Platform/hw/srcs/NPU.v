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
//   X : M x K int8, row-major       (1 <= M <= 128)
//   W : N x K int8, row-major       (1 <= N <= 2048, 4 <= K <= 2048, K % 4 == 0)
//   B : N int32 (optional)
//   Y : 64-column tiles; byte (m, n) at Y + (n/64)*tile_stride
//         + m*row_stride + n%64   (or m + (n%64)*row_stride when transposed)
//   All addresses and strides are multiples of 4 bytes.
//
// Units (all share the one AXI master port, one unit runs at a time)
//   * mm_array : 128-PE 1-D systolic array, 4 weight columns per pass, one
//                32-bit weight word is consumed every two clk cycles
//   * ln_unit  : residual add + layer norm (11 TFLite operators)
//   * sm_unit  : attention score mask + softmax
//   * cp_unit  : strided word copy (embedding GATHER)
//
// CPU interface (CUSTOM-0, blocking until NPU_done)
//   funct3 0 : COMPUTE  NPU_out = rs1 + rs2 + funct7        (platform test)
//   funct3 1 : AXI_RD   NPU_out = mem32[rs1]                (debug, idle only)
//   funct3 2 : AXI_WR   mem32[rs1] = rs2                    (debug, idle only)
//   funct3 3 : CFG      reg[funct7] = rs1, reg[funct7+1] = rs2
//                         0 X  1 W  2 B  3 Y  4 M  5 K  6 N  7 in_off
//                         8 out_off  9 mult  10 shift  11 act_min
//                         12 act_max 13 flags(bit0 = has_bias)  14 w_off
//                         15 {drop / record all-zero columns, transposed output
//                            tiles, keep X banks}
//                         44 output row stride  45 output tile stride (bytes)
//                         16 A 17 B 18 Y 19 params 20 rows 21 cols (LN / SM unit)
//                            21 bit 16 / 17: A / B is one row used for all rows (LN)
//                         34 CP_SRC 35 CP_DST 36 words 37 rows 38 planes
//                         39 sstride 40 dstride 41 splane 42 dplane (cp_unit.v)
//   funct3 4 : START    launch a matrix-multiply run (returns immediately)
//   funct3 5 : WAIT     block until all runs are finished, NPU_out = cycles
//   funct3 6 : LN / SM  funct7 = 0: residual add + layer norm (ln_unit.v)
//                       funct7 = 1: attention mask + softmax  (sm_unit.v)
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
    assign M_AXI_RREADY  = 1'b1;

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
    reg        c_rec, c_skip;                           // record / drop all-zero columns
    reg        c_gat;                                   // live columns: W may be read from c_wg
    reg [31:0] c_wg;                                    // W grouped by column, see mm_array
    reg        c_keepx, c_trn;                          // reuse X banks / transposed output tiles
    reg [15:0] c_rstr, c_tstr;                          // output row / tile strides (bytes)
    // layer-norm / softmax unit configuration
    reg [31:0] e_a, e_b, e_y, e_p;
    reg [10:0] e_rows;
    reg [ 9:0] e_cols;
    reg [ 1:0] e_rep;                                   // LN: operand A / B is one repeated row
    reg [31:0] k_src, k_dst, k_ss, k_ds, k_sp, k_dp;     // copy unit
    reg [15:0] k_words, k_rows, k_planes;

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
            6'd15: begin c_keepx <= v[0]; c_trn <= v[1]; c_rec <= v[2]; c_skip <= v[3]; c_gat <= v[4]; end
            6'd16: e_a      <= v;
            6'd17: e_b      <= v;
            6'd18: e_y      <= v;
            6'd19: e_p      <= v;
            6'd20: e_rows   <= v[10:0];
            6'd21: begin e_cols <= v[9:0]; e_rep <= v[17:16]; end
            6'd34: k_src    <= v;
            6'd35: k_dst    <= v;
            6'd36: k_words  <= v[15:0];
            6'd37: k_rows   <= v[15:0];
            6'd38: k_planes <= v[15:0];
            6'd39: k_ss     <= v;
            6'd40: k_ds     <= v;
            6'd41: k_sp     <= v;
            6'd42: k_dp     <= v;
            6'd44: c_rstr   <= v[15:0];
            6'd45: c_tstr   <= v[15:0];
            6'd46: c_wg     <= v;
            default: ;
        endcase
    endtask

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
    reg         ew_running;              // LN / SM / copy unit active
    reg         ln_go, sm_go, cp_go;
    reg  [1:0]  u_sel;                   // AXI owner while ew_running: 0 LN, 1 SM, 2 copy
    wire        ln_busy, sm_busy, cp_busy;
    wire        ew_busy = ln_busy | sm_busy | cp_busy;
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
            ln_go      <= 1'b0;
            sm_go      <= 1'b0;
            ew_running <= 1'b0;
            ew_busy_d  <= 1'b0;
            cp_go      <= 1'b0;
            u_sel      <= 2'd0;
            c_x <= 32'd0; c_w <= 32'd0; c_b <= 32'd0; c_y <= 32'd0;
            c_m <= 8'd1;  c_k <= 12'd4; c_n <= 12'd4;
            c_inoff <= 32'd0; c_outoff <= 32'd0; c_mult <= 32'd0; c_shift <= 32'd0;
            c_amin <= 32'hFFFF_FF80; c_amax <= 32'd127; c_hasb <= 1'b0; c_woff <= 32'd0;
            c_keepx <= 1'b0; c_trn <= 1'b0; c_rec <= 1'b0; c_skip <= 1'b0; c_gat <= 1'b0; c_wg <= 32'd0; c_rstr <= 16'd0; c_tstr <= 16'd64;
        end else begin
            NPU_done  <= 1'b0;
            run_go    <= 1'b0;
            dbg_go_rd <= 1'b0;
            dbg_go_wr <= 1'b0;
            ln_go     <= 1'b0;
            sm_go     <= 1'b0;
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
                            ln_go      <= !f7[0];
                            sm_go      <=  f7[0];
                            u_sel      <= {1'b0, f7[0]};
                            run_cycles <= 32'd0;
                            NPU_out    <= 32'd0;
                            NPU_done   <= 1'b1;
                        end
                        F3_CP: begin
                            ew_running <= 1'b1;
                            cp_go      <= 1'b1;
                            u_sel      <= 2'd2;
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
    // matrix-multiply engine
    // ------------------------------------------------------------------
    wire        mm_own = !dbg_busy && !ew_running;
    wire        ar_v, aw_v, w_v, w_last_r;
    wire [31:0] ar_a, aw_a, w_d;
    wire [ 7:0] ar_l, aw_l;
    wire [ 3:0] w_strb_r;

    mm_array u_mm (
        .clk(clk), .rst_n(rst_n),
        .run_go(run_go), .running(running), .finish(run_finish),
        .c_x(c_x), .c_w(c_w), .c_b(c_b), .c_y(c_y), .c_m(c_m), .c_k(c_k), .c_n(c_n),
        .c_inoff(c_inoff), .c_outoff(c_outoff), .c_mult(c_mult), .c_shift(c_shift),
        .c_amin(c_amin), .c_amax(c_amax), .c_woff(c_woff), .c_hasb(c_hasb),
        .c_keepx(c_keepx), .c_trn(c_trn), .c_rec(c_rec), .c_skip(c_skip),
        .c_gat(c_gat), .c_wg(c_wg), .c_rstr(c_rstr), .c_tstr(c_tstr),
        .arvalid(ar_v), .araddr(ar_a), .arlen(ar_l), .arready(M_AXI_ARREADY && mm_own),
        .rvalid(M_AXI_RVALID && mm_own), .rdata(M_AXI_RDATA), .rlast(M_AXI_RLAST),
        .awvalid(aw_v), .awaddr(aw_a), .awlen(aw_l), .awready(M_AXI_AWREADY && mm_own),
        .wvalid(w_v), .wdata(w_d), .wstrb(w_strb_r), .wlast(w_last_r),
        .wready(M_AXI_WREADY && mm_own), .bvalid(M_AXI_BVALID && mm_own)
    );

    // ------------------------------------------------------------------
    // layer-norm (0), softmax (1) and copy (2) units; one owns the AXI port
    // ------------------------------------------------------------------
    wire [2:0]  u_go = {cp_go, sm_go, ln_go};
    wire [2:0]  u_busy, u_arv, u_awv, u_wv, u_wl;
    wire [31:0] u_ara [0:2];
    wire [31:0] u_awa [0:2];
    wire [31:0] u_wd  [0:2];
    wire [ 7:0] u_arl [0:2];
    wire [ 7:0] u_awl [0:2];
    wire [ 3:0] u_ws  [0:2];
    wire [2:0]  u_ch = ew_running ? (3'b001 << u_sel) : 3'b000;
    assign {cp_busy, sm_busy, ln_busy} = u_busy;
    wire        e_arv   = u_arv[u_sel];
    wire        e_awv   = u_awv[u_sel];
    wire        e_wv    = u_wv[u_sel];
    wire        e_wlast = u_wl[u_sel];
    wire [31:0] e_ara   = u_ara[u_sel];
    wire [31:0] e_awa   = u_awa[u_sel];
    wire [31:0] e_wd    = u_wd[u_sel];
    wire [ 7:0] e_arl   = u_arl[u_sel];
    wire [ 7:0] e_awl   = u_awl[u_sel];
    wire [ 3:0] e_ws    = u_ws[u_sel];

    ln_unit u_ln (
        .clk    (clk), .rst_n  (rst_n), .go (u_go[0]), .busy (u_busy[0]),
        .a_addr (e_a), .b_addr (e_b), .y_addr (e_y), .p_addr (e_p), .rows (e_rows[9:0]), .cols (e_cols), .rep (e_rep),
        .arvalid(u_arv[0]), .araddr(u_ara[0]), .arlen(u_arl[0]), .arready(M_AXI_ARREADY && u_ch[0]),
        .rvalid (M_AXI_RVALID && u_ch[0]), .rdata(M_AXI_RDATA), .rlast(M_AXI_RLAST),
        .awvalid(u_awv[0]), .awaddr(u_awa[0]), .awlen(u_awl[0]), .awready(M_AXI_AWREADY && u_ch[0]),
        .wvalid (u_wv[0]), .wdata(u_wd[0]), .wstrb(u_ws[0]), .wlast(u_wl[0]),
        .wready (M_AXI_WREADY && u_ch[0]), .bvalid (M_AXI_BVALID && u_ch[0])
    );

    sm_unit u_sm (
        .clk    (clk), .rst_n  (rst_n), .go (u_go[1]), .busy (u_busy[1]),
        .x_addr (e_a), .y_addr (e_y), .p_addr (e_p), .rows (e_rows), .cols (e_cols[7:0]),
        .arvalid(u_arv[1]), .araddr(u_ara[1]), .arlen(u_arl[1]), .arready(M_AXI_ARREADY && u_ch[1]),
        .rvalid (M_AXI_RVALID && u_ch[1]), .rdata(M_AXI_RDATA), .rlast(M_AXI_RLAST),
        .awvalid(u_awv[1]), .awaddr(u_awa[1]), .awlen(u_awl[1]), .awready(M_AXI_AWREADY && u_ch[1]),
        .wvalid (u_wv[1]), .wdata(u_wd[1]), .wstrb(u_ws[1]), .wlast(u_wl[1]),
        .wready (M_AXI_WREADY && u_ch[1]), .bvalid (M_AXI_BVALID && u_ch[1])
    );

    cp_unit u_cp (
        .clk    (clk), .rst_n  (rst_n), .go (u_go[2]), .busy (u_busy[2]),
        .src (k_src), .dst (k_dst), .words (k_words), .rows (k_rows), .planes (k_planes),
        .sstride (k_ss), .dstride (k_ds), .splane (k_sp), .dplane (k_dp),
        .arvalid(u_arv[2]), .araddr(u_ara[2]), .arlen(u_arl[2]), .arready(M_AXI_ARREADY && u_ch[2]),
        .rvalid (M_AXI_RVALID && u_ch[2]), .rdata(M_AXI_RDATA), .rlast(M_AXI_RLAST),
        .awvalid(u_awv[2]), .awaddr(u_awa[2]), .awlen(u_awl[2]), .awready(M_AXI_AWREADY && u_ch[2]),
        .wvalid (u_wv[2]), .wdata(u_wd[2]), .wstrb(u_ws[2]), .wlast(u_wl[2]),
        .wready (M_AXI_WREADY && u_ch[2]), .bvalid (M_AXI_BVALID && u_ch[2])
    );

    // ------------------------------------------------------------------
    // AXI output muxing (debug port / LN-SM-copy units / matmul engines)
    // ------------------------------------------------------------------
    assign M_AXI_ARVALID = dbg_busy ? dbg_arv  : ew_running ? e_arv  : ar_v;
    assign M_AXI_ARADDR  = dbg_busy ? dbg_addr : ew_running ? e_ara  : ar_a;
    assign M_AXI_ARLEN   = dbg_busy ? 8'd0     : ew_running ? e_arl  : ar_l;

    assign M_AXI_AWVALID = dbg_busy ? dbg_awv  : ew_running ? e_awv  : aw_v;
    assign M_AXI_AWADDR  = dbg_busy ? dbg_addr : ew_running ? e_awa  : aw_a;
    assign M_AXI_AWLEN   = dbg_busy ? 8'd0     : ew_running ? e_awl  : aw_l;

    assign M_AXI_WVALID  = dbg_busy ? dbg_wv   : ew_running ? e_wv   : w_v;
    assign M_AXI_WDATA   = dbg_busy ? dbg_wd   : ew_running ? e_wd   : w_d;
    assign M_AXI_WSTRB   = dbg_busy ? 4'b1111  : ew_running ? e_ws   : w_strb_r;
    assign M_AXI_WLAST   = dbg_busy ? 1'b1     : ew_running ? e_wlast : w_last_r;
endmodule
