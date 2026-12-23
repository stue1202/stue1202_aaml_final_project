`timescale 1ns / 1ps
// -----------------------------------------------------------------------------
// cp_unit : word-aligned 3-level strided copy (DMA) for RESHAPE / TRANSPOSE
//
//   for p in [0, planes):  for r in [0, rows):  copy `words` 32-bit words
//       src + p*splane + r*sstride  ->  dst + p*dplane + r*dstride
//
// All addresses and strides are byte addresses that must be multiples of 4.
// A reader and a writer walk the same (p, r, offset) sequence independently;
// data flows through a 256-word FIFO, so reads and writes overlap. Bursts
// never cross a row end or a 4 KB boundary; at most 2 read bursts and 2 write
// bursts are outstanding (NPU SmartConnect port limits).
// -----------------------------------------------------------------------------
module cp_unit (
    input             clk,
    input             rst_n,
    input             go,
    output reg        busy,

    input      [31:0] src,
    input      [31:0] dst,
    input      [15:0] words,       // >= 1
    input      [15:0] rows,        // >= 1
    input      [15:0] planes,      // >= 1
    input      [31:0] sstride,
    input      [31:0] dstride,
    input      [31:0] splane,
    input      [31:0] dplane,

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
    // FIFO (distributed RAM, async read)
    // ------------------------------------------------------------------
    (* ram_style = "distributed" *) reg [31:0] fifo [0:255];
    reg [7:0] wp, rp;
    reg [8:0] cnt;        // words in the FIFO
    reg [8:0] infl;       // words requested but not yet received

    wire rbeat = busy && rvalid;
    wire wbeat = wvalid && wready;

    always @(posedge clk) if (rbeat) fifo[wp] <= rdata;
    assign wdata = fifo[rp];
    assign wstrb = 4'b1111;

    // ------------------------------------------------------------------
    // reader walker
    // ------------------------------------------------------------------
    reg [31:0] r_row, r_plane;   // current row / plane base address
    reg [15:0] r_off, r_r, r_p;  // word offset in row, row index, plane index
    reg        r_done;
    wire [31:0] r_addr = r_row + {14'd0, r_off, 2'b00};
    wire [10:0] r_to4k = 11'd1024 - {1'b0, r_addr[11:2]};
    wire [15:0] r_left = words - r_off;
    wire [ 6:0] r_l1   = (r_left < 16'd64) ? r_left[6:0] : 7'd64;
    wire [ 6:0] r_len  = ({4'd0, r_l1} > r_to4k) ? r_to4k[6:0] : r_l1;
    reg  [ 1:0] ar_out;
    // burst address / length are registered one cycle before they are used
    reg  [31:0] r_addr_q;
    reg  [ 6:0] r_len_q;
    reg         r_rdy;
    wire        ar_ok  = busy && r_rdy && !r_done && !arvalid && ar_out < 2'd2 &&
                         ({1'b0, cnt} + {1'b0, infl} + {3'd0, r_len_q} <= 10'd256);

    // ------------------------------------------------------------------
    // writer walker
    // ------------------------------------------------------------------
    reg [31:0] w_row, w_plane;
    reg [15:0] w_off, w_r, w_p;
    reg        w_done;
    wire [31:0] w_addr = w_row + {14'd0, w_off, 2'b00};
    wire [10:0] w_to4k = 11'd1024 - {1'b0, w_addr[11:2]};
    wire [15:0] w_left = words - w_off;
    wire [ 6:0] w_l1   = (w_left < 16'd64) ? w_left[6:0] : 7'd64;
    wire [ 6:0] w_len  = ({4'd0, w_l1} > w_to4k) ? w_to4k[6:0] : w_l1;
    reg  [ 1:0] b_pend;
    reg  [ 6:0] beats;
    reg  [ 1:0] ws;
    localparam WS_IDLE = 2'd0, WS_AW = 2'd1, WS_W = 2'd2;
    reg  [31:0] w_addr_q;
    reg  [ 6:0] w_len_q;
    reg         w_rdy;
    wire        aw_ok  = busy && w_rdy && !w_done && ws == WS_IDLE && b_pend < 2'd2 &&
                         cnt >= {2'd0, w_len_q};
    always @(posedge clk) begin
        r_addr_q <= r_addr; r_len_q <= r_len; r_rdy <= busy && !ar_ok;
        w_addr_q <= w_addr; w_len_q <= w_len; w_rdy <= busy && !aw_ok;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy <= 1'b0;
            arvalid <= 1'b0; araddr <= 32'd0; arlen <= 8'd0;
            awvalid <= 1'b0; awaddr <= 32'd0; awlen <= 8'd0;
            wvalid <= 1'b0; wlast <= 1'b0;
            wp <= 8'd0; rp <= 8'd0; cnt <= 9'd0; infl <= 9'd0;
            r_row <= 32'd0; r_plane <= 32'd0; r_off <= 16'd0; r_r <= 16'd0; r_p <= 16'd0; r_done <= 1'b1;
            w_row <= 32'd0; w_plane <= 32'd0; w_off <= 16'd0; w_r <= 16'd0; w_p <= 16'd0; w_done <= 1'b1;
            ar_out <= 2'd0; b_pend <= 2'd0; beats <= 7'd0; ws <= WS_IDLE;
        end else begin
            cnt  <= cnt + (rbeat ? 9'd1 : 9'd0) - (wbeat ? 9'd1 : 9'd0);
            infl <= infl + (ar_ok ? {2'd0, r_len_q} : 9'd0) - (rbeat ? 9'd1 : 9'd0);
            ar_out <= ar_out + (ar_ok ? 2'd1 : 2'd0) - ((rbeat && rlast) ? 2'd1 : 2'd0);
            b_pend <= b_pend + ((awvalid && awready) ? 2'd1 : 2'd0) - (bvalid ? 2'd1 : 2'd0);
            if (rbeat) wp <= wp + 8'd1;

            if (go && !busy) begin
                busy  <= 1'b1;
                wp <= 8'd0; rp <= 8'd0; cnt <= 9'd0; infl <= 9'd0;
                ar_out <= 2'd0; b_pend <= 2'd0; ws <= WS_IDLE;
                r_row <= src; r_plane <= src; r_off <= 16'd0; r_r <= 16'd0; r_p <= 16'd0; r_done <= 1'b0;
                w_row <= dst; w_plane <= dst; w_off <= 16'd0; w_r <= 16'd0; w_p <= 16'd0; w_done <= 1'b0;
            end

            // ---------------- read requests ----------------
            if (arvalid && arready) arvalid <= 1'b0;
            if (ar_ok) begin
                arvalid <= 1'b1;
                araddr  <= r_addr_q;
                arlen   <= {1'b0, r_len_q} - 8'd1;
                if (r_off + {9'd0, r_len_q} == words) begin
                    r_off <= 16'd0;
                    if (r_r == rows - 16'd1) begin
                        r_r <= 16'd0;
                        if (r_p == planes - 16'd1) r_done <= 1'b1;
                        r_p     <= r_p + 16'd1;
                        r_plane <= r_plane + splane;
                        r_row   <= r_plane + splane;
                    end else begin
                        r_r   <= r_r + 16'd1;
                        r_row <= r_row + sstride;
                    end
                end else begin
                    r_off <= r_off + {9'd0, r_len_q};
                end
            end

            // ---------------- writes ----------------
            case (ws)
                WS_IDLE: if (aw_ok) begin
                    awvalid <= 1'b1;
                    awaddr  <= w_addr_q;
                    awlen   <= {1'b0, w_len_q} - 8'd1;
                    beats   <= w_len_q;
                    ws      <= WS_AW;
                    if (w_off + {9'd0, w_len_q} == words) begin
                        w_off <= 16'd0;
                        if (w_r == rows - 16'd1) begin
                            w_r <= 16'd0;
                            if (w_p == planes - 16'd1) w_done <= 1'b1;
                            w_p     <= w_p + 16'd1;
                            w_plane <= w_plane + dplane;
                            w_row   <= w_plane + dplane;
                        end else begin
                            w_r   <= w_r + 16'd1;
                            w_row <= w_row + dstride;
                        end
                    end else begin
                        w_off <= w_off + {9'd0, w_len_q};
                    end
                end
                WS_AW: if (awready) begin
                    awvalid <= 1'b0;
                    wvalid  <= 1'b1;
                    wlast   <= (beats == 7'd1);
                    ws      <= WS_W;
                end
                WS_W: if (wready) begin
                    rp    <= rp + 8'd1;
                    beats <= beats - 7'd1;
                    wlast <= (beats == 7'd2);
                    if (beats == 7'd1) begin
                        wvalid <= 1'b0;
                        ws     <= WS_IDLE;
                    end
                end
                default: ws <= WS_IDLE;
            endcase

            if (busy && r_done && w_done && ws == WS_IDLE && b_pend == 2'd0 &&
                ar_out == 2'd0 && !arvalid && !(awvalid && awready) && !go)
                busy <= 1'b0;
        end
    end
endmodule
