// o2v_cast_int — Cast între întregi (plan §5): păstrează biții de jos.
// Generator onnx2verilog v0.1. Verilog-2001.
//
// int->int: dacă W_OUT <= W_IN, trunchiază la biții de jos. Dacă W_OUT > W_IN,
// extinde: cu semn dacă sursa e signed (SGN_IN=1), altfel cu zero.

module o2v_cast_int #(
    parameter W_IN   = 32,
    parameter W_OUT  = 32,
    parameter SGN_IN = 1,
    parameter NUMEL  = 1,
    parameter AW_IN0 = 1,
    parameter AW_OUT = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    output wire [AW_IN0-1:0]  in0_addr,
    input  wire [W_IN-1:0]    in0_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [W_OUT-1:0]   out_wdata,
    output wire               out_we
);
    localparam S_IDLE = 2'd0, S_ADDR = 2'd1, S_WR = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;
    reg [31:0] k;

    assign in0_addr = k[AW_IN0-1:0];
    assign out_addr = k[AW_OUT-1:0];

    // Extindere/trunchiere la W_OUT, fără replicare cu factor 0 (valid în
    // Verilog-2001 strict chiar când W_IN == 64).
    wire sign_bit = in0_rdata[W_IN-1];
    // Vector de lucru pe 64 de biți: biții [W_IN-1:0] = valoarea; biții de sus =
    // semnul (dacă signed) sau 0. Construim prin selecție pe biți, nu prin {{0{..}}}.
    reg [63:0] ext;
    integer bi;
    always @(*) begin
        for (bi = 0; bi < 64; bi = bi + 1) begin
            if (bi < W_IN) ext[bi] = in0_rdata[bi];
            else           ext[bi] = (SGN_IN && sign_bit) ? 1'b1 : 1'b0;
        end
    end
    assign out_wdata = ext[W_OUT-1:0];
    assign out_we = (state == S_WR);

    wire last = (k == NUMEL-1);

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
