// o2v_concat2 — Concat cu 2 intrări, blocuri contigue (plan v5 M6). Verilog-2001.
//
// v0.1: concatenare contiguă în memoria plată (cazul outer==1, vezi
// src/params.rs::concat2). out[0..N0] = in0, out[N0..N0+N1] = in1. Clasa E
// (copiere exactă, orice dtype W). Inversul lui o2v_split2.

module o2v_concat2 #(
    parameter W       = 32,
    parameter N0      = 1,
    parameter N1      = 1,
    parameter AW_IN0  = 1,
    parameter AW_IN1  = 1,
    parameter AW_OUT  = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    output wire [AW_IN0-1:0]  in0_addr,
    input  wire [W-1:0]       in0_rdata,
    output wire [AW_IN1-1:0]  in1_addr,
    input  wire [W-1:0]       in1_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [W-1:0]       out_wdata,
    output wire               out_we
);
    localparam S_IDLE = 2'd0, S_ADDR = 2'd1, S_WR = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;
    reg [31:0] k;              // 0 .. N0+N1-1 pe tot blocul de ieșire
    localparam [31:0] NTOT = N0 + N1;

    wire in_first = (k < N0);
    wire [AW_IN1-1:0] k1 = k[AW_IN1-1:0] - N0[AW_IN1-1:0];   // offset în in1

    assign in0_addr = k[AW_IN0-1:0];
    assign in1_addr = k1;
    assign out_addr = k[AW_OUT-1:0];
    assign out_wdata = in_first ? in0_rdata : in1_rdata;
    assign out_we = (state == S_WR);

    wire last = (k == NTOT - 1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0; k <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin k <= 0; state <= S_ADDR; end
                S_ADDR: state <= S_WR;
                S_WR: begin
                    if (last) state <= S_DONE;
                    else begin k <= k + 1; state <= S_ADDR; end
                end
                S_DONE: begin done <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
