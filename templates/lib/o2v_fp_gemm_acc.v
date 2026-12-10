// o2v_fp_gemm_acc — Gemm 2D cu acumulare în f32 și O SINGURĂ rotunjire finală
// la tipul de I/O (EXP,MAN). Verilog-2001. Generator onnx2verilog v0.1.
//
// Y = alpha * (A' @ B') + beta * C, totul în f32, apoi îngustat o singură dată
// la tipul de ieșire (f16/bf16). Cerut de SPEC §5. ALPHA/BETA sunt tipare f32.
// Elementele A/B/C (tip EXP,MAN) sunt lărgite EXACT la f32 înainte de calcul.
//
// Folosit NUMAI pentru f16/bf16. f64 folosește nucleul nativ o2v_fp_gemm.
//
// Porturi: in0=A, in1=B, in2=C (dacă HAS_C). RAM sincronă (rdata în ciclul următor).

module o2v_fp_gemm_acc #(
    parameter EXP   = 5,
    parameter MAN   = 10,
    parameter M     = 1,
    parameter N     = 1,
    parameter K     = 1,
    parameter TRANSA = 0,
    parameter TRANSB = 0,
    parameter ALPHA = 32'h3F800000,  // 1.0 (tipar f32)
    parameter BETA  = 32'h3F800000,  // 1.0 (tipar f32)
    parameter HAS_C = 0,
    parameter CS_M  = 0,
    parameter CS_N  = 1,
    parameter NUMEL = 1,
    parameter AW_IN0 = 1,
    parameter AW_IN1 = 1,
    parameter AW_IN2 = 1,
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
    output wire [AW_IN2-1:0]  in2_addr,
    input  wire [EXP+MAN:0]   in2_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [EXP+MAN:0]   out_wdata,
    output wire               out_we
);
    localparam W = EXP + MAN + 1;
    localparam S_IDLE=3'd0, S_ADDR=3'd1, S_MAC=3'd2, S_POST=3'd3, S_WR=3'd4, S_DONE=3'd5;
    reg [2:0] state;

    reg [31:0] i, j, k;
    reg [31:0] acc;             // acumulator f32

    wire [31:0] a_addr = TRANSA ? (k*M + i) : (i*K + k);
    wire [31:0] b_addr = TRANSB ? (j*K + k) : (k*N + j);
    assign in0_addr = a_addr[AW_IN0-1:0];
    assign in1_addr = b_addr[AW_IN1-1:0];

    wire [31:0] c_addr = i*CS_M + j*CS_N;
    assign in2_addr = c_addr[AW_IN2-1:0];

    wire [31:0] y_addr = i*N + j;
    assign out_addr = y_addr[AW_OUT-1:0];

    // Lărgire exactă A/B/C la f32.
    wire [31:0] a_f32, b_f32, c_f32;
    o2v_fp_widen #(.EXP(EXP), .MAN(MAN)) u_wa (.x(in0_rdata), .y(a_f32));
    o2v_fp_widen #(.EXP(EXP), .MAN(MAN)) u_wb (.x(in1_rdata), .y(b_f32));
    o2v_fp_widen #(.EXP(EXP), .MAN(MAN)) u_wc (.x(in2_rdata), .y(c_f32));

    // MAC f32: prod = A*B (rotunjit), acc_next = acc + prod (rotunjit).
    wire [31:0] prod_f32, acc_next;
    o2v_fp_mul #(.EXP(8), .MAN(23)) u_mul (.a(a_f32), .b(b_f32), .y(prod_f32));
    o2v_fp_add #(.EXP(8), .MAN(23)) u_add (.a(acc), .b(prod_f32), .y(acc_next));

    // Post f32: y_f32 = alpha*acc + beta*C (fiecare mul/add rotunjit în f32).
    wire [31:0] alpha_f = ALPHA[31:0];
    wire [31:0] beta_f  = BETA[31:0];
    wire [31:0] ya_f32, bc_f32, yfull_f32;
    o2v_fp_mul #(.EXP(8), .MAN(23)) u_alpha (.a(alpha_f), .b(acc),   .y(ya_f32));
    o2v_fp_mul #(.EXP(8), .MAN(23)) u_beta  (.a(beta_f),  .b(c_f32), .y(bc_f32));
    o2v_fp_add #(.EXP(8), .MAN(23)) u_post  (.a(ya_f32),  .b(bc_f32), .y(yfull_f32));

    // Rezultatul f32 final (înainte de îngustare), apoi O SINGURĂ rotunjire.
    wire [31:0] y_f32 = HAS_C ? yfull_f32 : ya_f32;
    wire [W-1:0] y_narrow;
    o2v_fp_narrow #(.EXP(EXP), .MAN(MAN)) u_narrow (.x(y_f32), .y(y_narrow));

    // acc menținut pe durata S_POST/S_WR, deci y_narrow e valid când out_we=1.
    assign out_wdata = y_narrow;
    assign out_we = (state == S_WR);

    wire last_k = (k == K-1);
    wire last_j = (j == N-1);
    wire last_i = (i == M-1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0;
            i <= 0; j <= 0; k <= 0; acc <= 32'd0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    i <= 0; j <= 0; k <= 0; acc <= 32'd0;
                    state <= S_ADDR;
                end
                S_ADDR: state <= S_MAC;
                S_MAC: begin
                    acc <= acc_next;
                    if (last_k) state <= S_POST;
                    else begin k <= k + 1; state <= S_ADDR; end
                end
                S_POST: begin
                    // acc stabil; y_narrow(y_f32) va fi valid în S_WR.
                    state <= S_WR;
                end
                S_WR: begin
                    acc <= 32'd0;   // reset abia la ieșirea din S_WR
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
