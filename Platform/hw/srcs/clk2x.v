`timescale 1ns / 1ps
// -----------------------------------------------------------------------------
// clk2x : phase-aligned double-rate clock for the DSPs of the matmul array.
// The clock is internal to the NPU; every fast register is timed against the
// platform clock (both edges coincide), so no synchronisers are needed.
// VCO = 12 x clk (valid for 50..100 MHz platform clocks).
// -----------------------------------------------------------------------------
module clk2x (
    input  clk,
`ifdef VERILATOR
    input  clk2x_sim,
`endif
    output clk2
);
`ifdef VERILATOR
    assign clk2 = clk2x_sim;
`else
    wire fb, fbg, c2;
    MMCME2_BASE #(
        .BANDWIDTH        ("OPTIMIZED"),
        .CLKIN1_PERIOD    (15.0),
        .DIVCLK_DIVIDE    (1),
        .CLKFBOUT_MULT_F  (12.0),
        .CLKOUT0_DIVIDE_F (6.0)
    ) u_mmcm (
        .CLKIN1(clk), .CLKFBIN(fbg), .CLKFBOUT(fb), .CLKFBOUTB(),
        .CLKOUT0(c2), .CLKOUT0B(), .CLKOUT1(), .CLKOUT1B(), .CLKOUT2(), .CLKOUT2B(),
        .CLKOUT3(), .CLKOUT3B(), .CLKOUT4(), .CLKOUT5(), .CLKOUT6(),
        .LOCKED(), .PWRDWN(1'b0), .RST(1'b0)
    );
    BUFG u_fb (.I(fb), .O(fbg));
    BUFG u_c2 (.I(c2), .O(clk2));
`endif
endmodule
