// o2v_where — Where(cond, X, Y) elementwise cu broadcast (plan v5 M6). Verilog-2001.
//
// out[k] = cond ? X : Y, pe toate cele 3 intrări cu broadcast prin strides rank-4
// (0 pe axa de broadcast). cond e bool (lățime CW, de obicei 8); X/Y au lățimea W.
// Clasa E (selecție exactă, orice dtype W).

module o2v_where #(
    parameter W     = 32,
    parameter CW    = 8,       // lățimea condiției (bool = 8)
    parameter NUMEL = 1,
    parameter D0 = 1, parameter D1 = 1, parameter D2 = 1, parameter D3 = 1,
    parameter C0 = 0, parameter C1 = 0, parameter C2 = 0, parameter C3 = 1,
    parameter A0 = 0, parameter A1 = 0, parameter A2 = 0, parameter A3 = 1,
    parameter B0 = 0, parameter B1 = 0, parameter B2 = 0, parameter B3 = 1,
    parameter AW_IN0 = 1,      // cond
    parameter AW_IN1 = 1,      // X
    parameter AW_IN2 = 1,      // Y
    parameter AW_OUT = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    output wire [AW_IN0-1:0]  in0_addr,
    input  wire [CW-1:0]      in0_rdata,
    output wire [AW_IN1-1:0]  in1_addr,
    input  wire [W-1:0]       in1_rdata,
    output wire [AW_IN2-1:0]  in2_addr,
    input  wire [W-1:0]       in2_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [W-1:0]       out_wdata,
    output wire               out_we
);
    localparam S_IDLE = 2'd0, S_ADDR = 2'd1, S_WR = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;
    reg [31:0] c0, c1, c2, c3, k;

    wire [31:0] addr_c = c0*C0 + c1*C1 + c2*C2 + c3*C3;
    wire [31:0] addr_a = c0*A0 + c1*A1 + c2*A2 + c3*A3;
    wire [31:0] addr_b = c0*B0 + c1*B1 + c2*B2 + c3*B3;
    assign in0_addr = addr_c[AW_IN0-1:0];
    assign in1_addr = addr_a[AW_IN1-1:0];
    assign in2_addr = addr_b[AW_IN2-1:0];
    assign out_addr = k[AW_OUT-1:0];

    wire cond_true = (in0_rdata != {CW{1'b0}});
    assign out_wdata = cond_true ? in1_rdata : in2_rdata;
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
