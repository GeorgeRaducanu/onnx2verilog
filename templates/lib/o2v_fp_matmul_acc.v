// o2v_fp_matmul_acc — MatMul 2D secvențial cu acumulare în f32 și O SINGURĂ
// rotunjire finală la tipul de I/O (EXP,MAN). Verilog-2001.
// Generator onnx2verilog v0.1.
//
// Cerut de SPEC §5 pentru f16/bf16: "f16/bf16 -> f32 cu o singură rotunjire
// finală". Fiecare element A/B (tip EXP,MAN) este lărgit EXACT la f32, produsul
// și acumularea se fac în f32 (RNE, fără FMA), iar la final acumulatorul f32 este
// îngustat o singură dată la tipul de ieșire.
//
// Folosit NUMAI pentru f16/bf16 (EXP<=8, MAN<=23 => lărgirea la f32 e exactă).
// f64 folosește nucleul nativ o2v_fp_matmul (acc = f64 = ieșire).
//
// RAM sincronă: adresa prezentată într-un ciclu, rdata valid în următorul.

module o2v_fp_matmul_acc #(
    parameter EXP   = 5,
    parameter MAN   = 10,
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
    reg [31:0] acc;             // acumulator f32 (32 biti)

    wire [31:0] a_addr = i*K + k;
    wire [31:0] b_addr = k*N + j;
    assign in0_addr = a_addr[AW_IN0-1:0];
    assign in1_addr = b_addr[AW_IN1-1:0];

    wire [31:0] c_addr = i*N + j;
    assign out_addr = c_addr[AW_OUT-1:0];

    // Lărgire exactă a operanzilor la f32.
    wire [31:0] a_f32, b_f32;
    o2v_fp_widen #(.EXP(EXP), .MAN(MAN)) u_wa (.x(in0_rdata), .y(a_f32));
    o2v_fp_widen #(.EXP(EXP), .MAN(MAN)) u_wb (.x(in1_rdata), .y(b_f32));

    // Produs f32 (rotunjit) și acumulare f32 (rotunjită) — fără FMA.
    wire [31:0] prod_f32, acc_next;
    o2v_fp_mul #(.EXP(8), .MAN(23)) u_mul (.a(a_f32), .b(b_f32), .y(prod_f32));
    o2v_fp_add #(.EXP(8), .MAN(23)) u_add (.a(acc), .b(prod_f32), .y(acc_next));

    // Rotunjire finală UNICĂ: f32 -> tipul de ieșire (combinațional din acc).
    wire [W-1:0] y_narrow;
    o2v_fp_narrow #(.EXP(EXP), .MAN(MAN)) u_narrow (.x(acc), .y(y_narrow));

    // acc este menținut pe durata S_WR, deci y_narrow(acc) e valid când out_we=1.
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
                    acc <= acc_next;   // acc(f32) += a*b (f32, rotunjit separat)
                    if (last_k) state <= S_WR;
                    else begin k <= k + 1; state <= S_ADDR; end
                end
                S_WR: begin
                    // acc menținut până acum; îl resetăm abia la ieșirea din S_WR.
                    acc <= 32'd0;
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
