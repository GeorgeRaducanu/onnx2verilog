// o2v_fp_matmul — MatMul 2D secvențial în virgulă mobilă. Verilog-2001.
// Generator onnx2verilog v0.1.
//
// C[M,N] = A[M,K] * B[K,N], acumulare în ordinea crescătoare a lui k (fără FMA:
// produs rotunjit, apoi adunare rotunjită). acc inițial = +0.0.
// Folosește nucleele IEEE-754 o2v_fp_mul / o2v_fp_add (RNE, subnormale, inf/NaN).
//
// RAM sincronă: adresa prezentată într-un ciclu, rdata valid în următorul.

module o2v_fp_matmul #(
    parameter EXP   = 8,
    parameter MAN   = 23,
    parameter M     = 1,
    parameter N     = 1,
    parameter K     = 1,
    parameter NUMEL = 1,
    parameter AW_IN0 = 1,
    parameter AW_IN1 = 1,
    parameter AW_OUT = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    output wire [AW_IN0-1:0]  in0_addr,
    input  wire [EXP+MAN:0]   in0_rdata,
    output wire [AW_IN1-1:0]  in1_addr,
    input  wire [EXP+MAN:0]   in1_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [EXP+MAN:0]   out_wdata,
    output wire               out_we
);
    localparam W = EXP + MAN + 1;
    localparam S_IDLE = 3'd0, S_ADDR = 3'd1, S_MAC = 3'd2, S_WR = 3'd3, S_DONE = 3'd4;
    reg [2:0] state;

    reg [31:0] i, j, k;
    reg [W-1:0] acc;

    wire [31:0] a_addr = i*K + k;
    wire [31:0] b_addr = k*N + j;
    assign in0_addr = a_addr[AW_IN0-1:0];
    assign in1_addr = b_addr[AW_IN1-1:0];

    wire [31:0] c_addr = i*N + j;
    assign out_addr = c_addr[AW_OUT-1:0];
    assign out_wdata = acc;
    assign out_we = (state == S_WR);

    // produs rotunjit, apoi acumulare rotunjită (fără FMA).
    wire [W-1:0] prod;
    wire [W-1:0] acc_next;
    o2v_fp_mul #(.EXP(EXP), .MAN(MAN)) u_mul (.a(in0_rdata), .b(in1_rdata), .y(prod));
    o2v_fp_add #(.EXP(EXP), .MAN(MAN)) u_add (.a(acc), .b(prod), .y(acc_next));

    wire last_k = (k == K-1);
    wire last_j = (j == N-1);
    wire last_i = (i == M-1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0;
            i <= 0; j <= 0; k <= 0; acc <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    i <= 0; j <= 0; k <= 0; acc <= 0;
                    state <= S_ADDR;
                end
                S_ADDR: state <= S_MAC;
                S_MAC: begin
                    acc <= acc_next;   // acc = acc + a*b (rotunjit separat)
                    if (last_k) state <= S_WR;
                    else begin k <= k + 1; state <= S_ADDR; end
                end
                S_WR: begin
                    acc <= 0;
                    k <= 0;
                    if (last_j) begin
                        j <= 0;
                        if (last_i) state <= S_DONE;
                        else begin i <= i + 1; state <= S_ADDR; end
                    end else begin
                        j <= j + 1;
                        state <= S_ADDR;
                    end
                end
                S_DONE: begin done <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
