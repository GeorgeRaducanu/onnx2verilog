// o2v_fp_gemm — Gemm 2D în virgulă mobilă (ONNX Gemm). Verilog-2001.
// Generator onnx2verilog v0.1.
//
// Y = alpha * (A' @ B') + beta * C, unde A' = A^T dacă TRANSA, B' = B^T dacă TRANSB.
// C (bias) opțional (HAS_C), cu broadcast la [M,N] prin strides CS_M / CS_N.
// alpha/beta sunt constante f32 (biți) ca parametri. Acumulare secvențială pe k,
// fără FMA (mul rotunjit, add rotunjit). Nucleele IEEE-754: o2v_fp_mul/add.
//
// Porturi: in0=A, in1=B, in2=C (dacă HAS_C; altfel legat la 0 de top).
// RAM sincronă: adresa prezentată într-un ciclu, rdata valid în următorul.

module o2v_fp_gemm #(
    parameter EXP   = 8,
    parameter MAN   = 23,
    parameter M     = 1,
    parameter N     = 1,
    parameter K     = 1,
    parameter TRANSA = 0,
    parameter TRANSB = 0,
    parameter ALPHA = 32'h3F800000,  // 1.0
    parameter BETA  = 32'h3F800000,  // 1.0
    parameter HAS_C = 0,
    parameter CS_M  = 0,             // stride bias pe axa M (0 = broadcast)
    parameter CS_N  = 1,             // stride bias pe axa N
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
    reg [W-1:0] acc;

    // Adrese A/B ținând cont de transpunere (layout row-major al tensorului stocat).
    // A efectiv [M,K]: dacă TRANSA, A stocat [K,M] => element (k,i) la k*M+i;
    //                  altfel A stocat [M,K] => element (i,k) la i*K+k.
    wire [31:0] a_addr = TRANSA ? (k*M + i) : (i*K + k);
    // B efectiv [K,N]: dacă TRANSB, B stocat [N,K] => element (j,k) la j*K+k;
    //                  altfel B stocat [K,N] => element (k,j) la k*N+j.
    wire [31:0] b_addr = TRANSB ? (j*K + k) : (k*N + j);
    assign in0_addr = a_addr[AW_IN0-1:0];
    assign in1_addr = b_addr[AW_IN1-1:0];

    // Bias: C[i,j] prin strides broadcast.
    wire [31:0] c_addr = i*CS_M + j*CS_N;
    assign in2_addr = c_addr[AW_IN2-1:0];

    wire [31:0] y_addr = i*N + j;
    assign out_addr = y_addr[AW_OUT-1:0];

    // Nucleu MAC: prod = A*B (rotunjit), acc_next = acc + prod (rotunjit).
    wire [W-1:0] prod;
    wire [W-1:0] acc_next;
    o2v_fp_mul #(.EXP(EXP), .MAN(MAN)) u_mul (.a(in0_rdata), .b(in1_rdata), .y(prod));
    o2v_fp_add #(.EXP(EXP), .MAN(MAN)) u_add (.a(acc), .b(prod), .y(acc_next));

    // Post: y = alpha*acc + beta*C (fiecare mul/add rotunjit separat).
    wire [W-1:0] alpha_c = ALPHA[W-1:0];
    wire [W-1:0] beta_c  = BETA[W-1:0];
    wire [W-1:0] ya;     // alpha * acc
    wire [W-1:0] bc;     // beta  * C
    wire [W-1:0] y_full; // alpha*acc + beta*C
    o2v_fp_mul #(.EXP(EXP), .MAN(MAN)) u_alpha (.a(alpha_c), .b(acc),       .y(ya));
    o2v_fp_mul #(.EXP(EXP), .MAN(MAN)) u_beta  (.a(beta_c),  .b(in2_rdata), .y(bc));
    o2v_fp_add #(.EXP(EXP), .MAN(MAN)) u_post  (.a(ya),      .b(bc),        .y(y_full));

    reg [W-1:0] y_reg;
    assign out_wdata = y_reg;
    assign out_we = (state == S_WR);

    wire last_k = (k == K-1);
    wire last_j = (j == N-1);
    wire last_i = (i == M-1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0;
            i <= 0; j <= 0; k <= 0; acc <= 0; y_reg <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    i <= 0; j <= 0; k <= 0; acc <= 0;
                    state <= S_ADDR;
                end
                S_ADDR: state <= S_MAC;
                S_MAC: begin
                    acc <= acc_next;
                    if (last_k) state <= S_POST;
                    else begin k <= k + 1; state <= S_ADDR; end
                end
                // S_POST: adresa bias e prezentată din S_ADDR/S_MAC (i,j stabile).
                // in2_rdata e valid aici (un ciclu după ultima adresă prezentată
                // cu i,j curenți). Calculăm y și trecem la scriere.
                S_POST: begin
                    y_reg <= HAS_C ? y_full : ya;
                    state <= S_WR;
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
