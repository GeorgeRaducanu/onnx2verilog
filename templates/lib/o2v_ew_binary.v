// o2v_ew_binary — schelet elementwise binar pe întregi, cu broadcast (plan §7).
// Generator onnx2verilog v0.1. Verilog-2001.
//
// Parametrizat pe lățime W, cu semn (SGN) și operație (OP):
//   OP: 0=Add, 1=Sub, 2=Mul, 3=Max, 4=Min
// Aritmetica Add/Sub/Mul face wrap în complement față de 2 la lățimea W (§5).
// Max/Min respectă semnul prin SGN.
//
// Broadcast prin strides pe 4 axe (0 pe axa de broadcast). Interfața standard §6.

module o2v_ew_binary #(
    parameter W     = 32,
    parameter SGN   = 1,       // 1 = signed, 0 = unsigned (pentru Max/Min)
    parameter OP    = 0,
    parameter NUMEL = 1,
    parameter D0 = 1, parameter D1 = 1, parameter D2 = 1, parameter D3 = 1,
    parameter A0 = 0, parameter A1 = 0, parameter A2 = 0, parameter A3 = 1,
    parameter B0 = 0, parameter B1 = 0, parameter B2 = 0, parameter B3 = 1,
    parameter AW_IN0 = 1,
    parameter AW_IN1 = 1,
    parameter AW_OUT = 1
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

    reg [31:0] c0, c1, c2, c3, k;

    wire [31:0] addr_a = c0*A0 + c1*A1 + c2*A2 + c3*A3;
    wire [31:0] addr_b = c0*B0 + c1*B1 + c2*B2 + c3*B3;
    assign in0_addr = addr_a[AW_IN0-1:0];
    assign in1_addr = addr_b[AW_IN1-1:0];
    assign out_addr = k[AW_OUT-1:0];

    // Comparație cu semn sau fără semn pentru Max/Min.
    wire signed [W-1:0] a_s = in0_rdata;
    wire signed [W-1:0] b_s = in1_rdata;
    wire a_lt_b = SGN ? (a_s < b_s) : (in0_rdata < in1_rdata);

    reg [W-1:0] result;
    always @(*) begin
        case (OP)
            0: result = in0_rdata + in1_rdata;   // Add (wrap)
            1: result = in0_rdata - in1_rdata;   // Sub (wrap)
            2: result = in0_rdata * in1_rdata;   // Mul (wrap pe W)
            3: result = a_lt_b ? in1_rdata : in0_rdata; // Max
            4: result = a_lt_b ? in0_rdata : in1_rdata; // Min
            default: result = {W{1'b0}};
        endcase
    end
    assign out_wdata = result;
    assign out_we = (state == S_WR);

    wire last = (k == NUMEL-1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0;
            c0 <= 0; c1 <= 0; c2 <= 0; c3 <= 0; k <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    c0 <= 0; c1 <= 0; c2 <= 0; c3 <= 0; k <= 0;
                    state <= S_ADDR;
                end
                S_ADDR: state <= S_WR;
                S_WR: begin
                    if (last) state <= S_DONE;
                    else begin
                        k <= k + 1;
                        if (c3 == D3-1) begin
                            c3 <= 0;
                            if (c2 == D2-1) begin
                                c2 <= 0;
                                if (c1 == D1-1) begin c1 <= 0; c0 <= c0 + 1; end
                                else c1 <= c1 + 1;
                            end else c2 <= c2 + 1;
                        end else c3 <= c3 + 1;
                        state <= S_ADDR;
                    end
                end
                S_DONE: begin done <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
