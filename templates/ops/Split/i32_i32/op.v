// o2v_split2 — Split cu 2 ieșiri, blocuri contigue (M5e multi-output). Verilog-2001.
//
// v0.1: ieșirile sunt blocuri contigue în memoria plată a intrării (cazul
// outer==1, vezi src/params.rs::split). out0 = in[0..N0], out1 = in[N0..N0+N1].
// Clasa E (copiere exactă, orice dtype de lățime W).
//
// Portul de ieșire 0 folosește numele clasice `out_*`; portul 1 `out1_*`
// (contractul multi-output din emit_verilog.rs).

module o2v_split2 #(
    parameter W       = 32,
    parameter N0      = 1,
    parameter N1      = 1,
    parameter AW_IN0  = 1,
    parameter AW_OUT0 = 1,
    parameter AW_OUT1 = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    output wire [AW_IN0-1:0]  in0_addr,
    input  wire [W-1:0]       in0_rdata,
    // ieșirea 0
    output wire [AW_OUT0-1:0] out_addr,
    output wire [W-1:0]       out_wdata,
    output wire               out_we,
    // ieșirea 1
    output wire [AW_OUT1-1:0] out1_addr,
    output wire [W-1:0]       out1_wdata,
    output wire               out1_we
);
    localparam S_IDLE = 2'd0, S_ADDR = 2'd1, S_WR = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;
    // k numără pe tot blocul concatenat [0 .. N0+N1).
    reg [31:0] k;
    localparam [31:0] NTOT = N0 + N1;

    // Adresa de citire = k (parcurgem intrarea liniar).
    assign in0_addr = k[AW_IN0-1:0];

    // Suntem pe prima jumătate (out0) cât k < N0, apoi pe out1.
    wire in_first = (k < N0);
    wire [AW_OUT1-1:0] k1 = k[AW_OUT1-1:0] - N0[AW_OUT1-1:0];  // offset în out1

    assign out_addr  = k[AW_OUT0-1:0];
    assign out_wdata = in0_rdata;
    assign out_we    = (state == S_WR) && in_first;

    assign out1_addr  = k1;
    assign out1_wdata = in0_rdata;
    assign out1_we    = (state == S_WR) && !in_first;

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
