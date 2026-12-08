// o2v_matmul_seq — MatMul 2D secvențial pe întregi (plan §5, §7). Verilog-2001.
//
// C[M,N] = A[M,K] * B[K,N], acumulare în ordinea crescătoare a indicelui k.
// Pentru întregi: acumulatorul = tipul de ieșire (wrap pe W).
//
// Adrese (row-major): A[i,k]=i*K+k ; B[k,j]=k*N+j ; C[i,j]=i*N+j.
// RAM sincronă: adresa prezentată într-un ciclu, rdata valid în următorul.

module o2v_matmul_seq #(
    parameter W     = 32,
    parameter SGN   = 1,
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
    input  wire [W-1:0]       in0_rdata,
    output wire [AW_IN1-1:0]  in1_addr,
    input  wire [W-1:0]       in1_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [W-1:0]       out_wdata,
    output wire               out_we
);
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
    assign out_we = (state == S_WR);  // combinatoric: scrierea RAM e sincronă

    // produs pe W (wrap); biții de jos sunt corecți pe W pentru întregi
    wire [W-1:0] prod = in0_rdata * in1_rdata;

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
                    acc <= acc + prod;   // acumulare secvențială pe k
                    if (last_k) state <= S_WR;
                    else begin k <= k + 1; state <= S_ADDR; end
                end
                S_WR: begin
                    // out_we combinatoric în S_WR; scrierea commit la ieșire.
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
