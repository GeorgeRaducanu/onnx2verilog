// o2v_bitwise_unary — NOT elementwise unar pe W biți. Verilog-2001.
//
//   OP: 0 = Not logic (bool): out = (in == 0) ? 1 : 0, pe 8 biți 0/1
//       1 = BitwiseNot (întreg): out = ~in, pe W biți
//
// Interfața standard §6. Fără broadcast (unar, shape identic).

module o2v_bitwise_unary #(
    parameter W     = 8,
    parameter OP    = 0,
    parameter NUMEL = 1,
    parameter AW_IN0 = 1,
    parameter AW_OUT = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    output wire [AW_IN0-1:0]  in0_addr,
    input  wire [W-1:0]       in0_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [W-1:0]       out_wdata,
    output wire               out_we
);
    localparam S_IDLE = 2'd0, S_ADDR = 2'd1, S_WR = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;
    reg [31:0] k;

    assign in0_addr = k[AW_IN0-1:0];
    assign out_addr = k[AW_OUT-1:0];

    wire logic_not = (in0_rdata == {W{1'b0}});

    reg [W-1:0] result;
    always @(*) begin
        case (OP)
            0: result = {{(W-1){1'b0}}, logic_not}; // Not logic (bool 0/1)
            1: result = ~in0_rdata;                 // BitwiseNot
            default: result = {W{1'b0}};
        endcase
    end
    assign out_wdata = result;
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
