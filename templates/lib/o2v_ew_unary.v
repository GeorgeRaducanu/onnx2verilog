// o2v_ew_unary — schelet elementwise unar pe întregi (plan §7). Verilog-2001.
//
// Parametrizat pe lățime W, semn (SGN) și operație (OP):
//   OP: 0=Relu, 1=Neg, 2=Abs
// Relu: negativ -> 0 (semnul = bitul W-1 dacă SGN). Neg/Abs cu wrap pe W.

module o2v_ew_unary #(
    parameter W     = 32,
    parameter SGN   = 1,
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

    wire neg = SGN ? in0_rdata[W-1] : 1'b0;  // Relu: negativ doar dacă signed
    wire [W-1:0] negated = (~in0_rdata) + 1'b1;

    reg [W-1:0] result;
    always @(*) begin
        case (OP)
            0: result = neg ? {W{1'b0}} : in0_rdata;        // Relu
            1: result = negated;                            // Neg (wrap)
            2: result = (SGN && in0_rdata[W-1]) ? negated : in0_rdata; // Abs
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
