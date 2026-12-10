// o2v_matmulinteger — ONNX MatMulInteger. Verilog-2001. Generator onnx2verilog v0.1.
//
// Y[M,N] int32 = (int32(A) - a_zp) @ (int32(B) - b_zp), acumulare secvențială în
// ordinea crescătoare a lui k, fără wrap (int8/uint8 inputs => produsele încap).
// A,B sunt int8 (SGN=1) sau uint8 (SGN=0); zero point are tipul matricei sale.
// Adrese row-major: A[i,k]=i*K+k ; B[k,j]=k*N+j ; Y[i,j]=i*N+j.
// RAM sincronă: adresa prezentată într-un ciclu, rdata valid în următorul.
//
// Zero point: in2=a_zp (dacă HAS_AZP), in3=b_zp (dacă HAS_BZP). 1-element memory:
// prezentăm adresa 0 într-o fază S_LOADZP și latch-uim valorile înainte de MAC.
// Dacă HAS_AZP/HAS_BZP=0 => zp=0.

module o2v_matmulinteger #(
    parameter M       = 1,
    parameter N       = 1,
    parameter K       = 1,
    parameter A_SGN   = 0,
    parameter B_SGN   = 0,
    parameter HAS_AZP = 0,
    parameter HAS_BZP = 0,
    parameter W_A     = 8,
    parameter W_B     = 8,
    parameter W_OUT   = 32,
    parameter AW_IN0  = 1,
    parameter AW_IN1  = 1,
    parameter AW_IN2  = 1,
    parameter AW_IN3  = 1,
    parameter AW_OUT  = 1,
    parameter NUMEL   = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    output wire [AW_IN0-1:0]  in0_addr,
    input  wire [W_A-1:0]     in0_rdata,
    output wire [AW_IN1-1:0]  in1_addr,
    input  wire [W_B-1:0]     in1_rdata,
    output wire [AW_IN2-1:0]  in2_addr,
    input  wire [W_A-1:0]     in2_rdata,
    output wire [AW_IN3-1:0]  in3_addr,
    input  wire [W_B-1:0]     in3_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [W_OUT-1:0]   out_wdata,
    output wire               out_we
);
    localparam S_IDLE  = 3'd0, S_LOADZP = 3'd1, S_LATCH = 3'd2,
               S_ADDR  = 3'd3, S_MAC    = 3'd4, S_WR    = 3'd5, S_DONE = 3'd6;
    reg [2:0] state;

    reg [31:0] i, j, k;
    // acumulator pe 32 de biți cu semn (int32, fără wrap pentru int8 inputs).
    reg signed [31:0] acc;

    // ---- zero points latch-uite (lățime de lucru pe 32 biți, cu semn) ----
    reg signed [31:0] a_zp, b_zp;

    // Adresa zp este mereu 0 (tensor cu 1 element).
    assign in2_addr = {AW_IN2{1'b0}};
    assign in3_addr = {AW_IN3{1'b0}};

    wire [31:0] a_addr = i*K + k;
    wire [31:0] b_addr = k*N + j;
    assign in0_addr = a_addr[AW_IN0-1:0];
    assign in1_addr = b_addr[AW_IN1-1:0];

    wire [31:0] c_addr = i*N + j;
    assign out_addr = c_addr[AW_OUT-1:0];
    assign out_wdata = acc;
    assign out_we = (state == S_WR);

    // Extindere cu semn a operanzilor la 32 de biți conform semnului tipului.
    wire signed [31:0] a_ext = A_SGN ? {{(32-W_A){in0_rdata[W_A-1]}}, in0_rdata}
                                     : {{(32-W_A){1'b0}},             in0_rdata};
    wire signed [31:0] b_ext = B_SGN ? {{(32-W_B){in1_rdata[W_B-1]}}, in1_rdata}
                                     : {{(32-W_B){1'b0}},             in1_rdata};

    // zp extins cu semn la latch (din in2/in3).
    wire signed [31:0] a_zp_in = A_SGN ? {{(32-W_A){in2_rdata[W_A-1]}}, in2_rdata}
                                       : {{(32-W_A){1'b0}},             in2_rdata};
    wire signed [31:0] b_zp_in = B_SGN ? {{(32-W_B){in3_rdata[W_B-1]}}, in3_rdata}
                                       : {{(32-W_B){1'b0}},             in3_rdata};

    // (a - a_zp) * (b - b_zp), produs pe 32 de biți cu semn.
    wire signed [31:0] a_adj = a_ext - a_zp;
    wire signed [31:0] b_adj = b_ext - b_zp;
    wire signed [31:0] prod  = a_adj * b_adj;

    wire last_k = (k == K-1);
    wire last_j = (j == N-1);
    wire last_i = (i == M-1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0;
            i <= 0; j <= 0; k <= 0; acc <= 0;
            a_zp <= 0; b_zp <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    i <= 0; j <= 0; k <= 0; acc <= 0;
                    a_zp <= 0; b_zp <= 0;
                    state <= S_LOADZP;   // prezintă adresa 0 pe in2/in3
                end
                S_LOADZP: state <= S_LATCH;  // rdata zp valid în ciclul următor
                S_LATCH: begin
                    if (HAS_AZP) a_zp <= a_zp_in;
                    if (HAS_BZP) b_zp <= b_zp_in;
                    state <= S_ADDR;
                end
                S_ADDR: state <= S_MAC;
                S_MAC: begin
                    acc <= acc + prod;   // acumulare secvențială pe k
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
