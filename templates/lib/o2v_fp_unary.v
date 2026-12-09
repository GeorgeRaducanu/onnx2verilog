// o2v_fp_unary — schelet elementwise unar în virgulă mobilă. Verilog-2001.
// Generator onnx2verilog v0.1.
//
// Parametrizat EXP/MAN și OP:
//   OP: 0=Relu, 1=Neg, 2=Abs
// Relu: NaN => NaN canonic; negativ nenul => +0; altfel neschimbat (−0 păstrat,
//       egal cu ORT: Relu(−0) = −0). Neg: inversează bitul de semn; NaN => canonic.
// Abs: șterge bitul de semn; NaN => NaN canonic pozitiv.

module o2v_fp_unary #(
    parameter EXP   = 8,
    parameter MAN   = 23,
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
    input  wire [EXP+MAN:0]   in0_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [EXP+MAN:0]   out_wdata,
    output wire               out_we
);
    localparam W = EXP + MAN + 1;
    localparam EMAX = (1 << EXP) - 1;
    localparam S_IDLE = 2'd0, S_ADDR = 2'd1, S_WR = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;
    reg [31:0] k;

    assign in0_addr = k[AW_IN0-1:0];
    assign out_addr = k[AW_OUT-1:0];

    wire        s  = in0_rdata[W-1];
    wire [EXP-1:0] e = in0_rdata[W-2:MAN];
    wire [MAN-1:0] f = in0_rdata[MAN-1:0];
    wire is_nan = (e == EMAX) && (f != 0);
    wire mag_nz = (e != 0) || (f != 0); // magnitudine nenulă (nu ±0)

    wire [W-1:0] nan_canon = {1'b0, {EXP{1'b1}}, 1'b1, {(MAN-1){1'b0}}};
    wire [W-1:0] pos_zero  = {W{1'b0}};
    wire [W-1:0] neg_in    = {~s, in0_rdata[W-2:0]};
    wire [W-1:0] abs_in    = {1'b0, in0_rdata[W-2:0]};

    reg [W-1:0] result;
    always @(*) begin
        case (OP)
            0: result = is_nan ? nan_canon :
                        (s && mag_nz) ? pos_zero : in0_rdata; // Relu
            1: result = is_nan ? nan_canon : neg_in;           // Neg
            2: result = is_nan ? nan_canon : abs_in;           // Abs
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
