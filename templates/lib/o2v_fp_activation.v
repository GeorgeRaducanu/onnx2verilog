// o2v_fp_activation — activări transcendente f32 (M7, clasa T). Verilog-2001.
//
// Iterează elementele și calculează, în funcție de OP:
//   OP=0 Exp:     y = exp(x)
//   OP=1 Sigmoid: y = 1 / (1 + exp(-x))
//   OP=2 Tanh:    y = (e^{2x}-1)/(e^{2x}+1), cu saturare |x|>=15 -> ±1
// Nucleul exp e o2v_exp (combinațional). Compunerile folosesc o2v_fp_add/div.
// Bit-exact cu refs::transcendental (aceleași operații f32, aceeași ordine).
// f32 only (EXP=8, MAN=23).

module o2v_fp_activation #(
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
    localparam S_IDLE = 2'd0, S_ADDR = 2'd1, S_WR = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;
    reg [31:0] k;

    assign in0_addr = k[AW_IN0-1:0];
    assign out_addr = k[AW_OUT-1:0];

    localparam [31:0] ONE = 32'h3F800000;  // 1.0
    localparam [31:0] TWO = 32'h40000000;  // 2.0
    // Saturare tanh: |x| >= 15 -> ±1 (ca ref-ul). 15.0 = 0x41700000.
    localparam [31:0] F15 = 32'h41700000;

    wire [31:0] x = in0_rdata;
    wire [31:0] one_neg = {~ONE[31], ONE[30:0]};  // -1.0
    wire [31:0] op_y;

    // Doar lanțul selectat de OP este elaborat (generate static); restul
    // nucleelor nu există în netlist. Expresiile sunt identice cu cele din
    // versiunea cu toate lanțurile conectate simultan.
    generate
        if (OP == 0) begin : g_exp
            // --- Exp ---
            o2v_exp #(.EXP(8), .MAN(23)) u_exp_x (.x(x), .y(op_y));
        end else if (OP == 1) begin : g_sigmoid
            // --- Sigmoid: exp(-x), 1/(1+e) ---
            wire [31:0] neg_x = {~x[31], x[30:0]};
            wire [31:0] exp_negx;
            o2v_exp #(.EXP(8), .MAN(23)) u_exp_negx (.x(neg_x), .y(exp_negx));
            wire [31:0] sig_den;      // 1 + exp(-x)
            o2v_fp_add #(.EXP(8), .MAN(23)) u_sig_add (.a(ONE), .b(exp_negx), .y(sig_den));
            o2v_fp_div #(.EXP(8), .MAN(23)) u_sig_div (.a(ONE), .b(sig_den), .y(op_y));
        end else if (OP == 2) begin : g_tanh
            // --- Tanh: e^{2x}, (e2-1)/(e2+1), saturare |x|>=15 ---
            wire [31:0] two_x;
            o2v_fp_mul #(.EXP(8), .MAN(23)) u_t_mul (.a(TWO), .b(x), .y(two_x));
            wire [31:0] e2;
            o2v_exp #(.EXP(8), .MAN(23)) u_exp_2x (.x(two_x), .y(e2));
            wire [31:0] t_num;        // e2 - 1
            o2v_fp_add #(.EXP(8), .MAN(23)) u_t_sub (.a(e2), .b(one_neg), .y(t_num));
            wire [31:0] t_den;        // e2 + 1
            o2v_fp_add #(.EXP(8), .MAN(23)) u_t_add (.a(e2), .b(ONE), .y(t_den));
            wire [31:0] t_div;        // (e2-1)/(e2+1)
            o2v_fp_div #(.EXP(8), .MAN(23)) u_t_div (.a(t_num), .b(t_den), .y(t_div));

            // NaN NU se saturează (exponent max ar da fals „>=15"); lăsăm
            // t_div, care propagă NaN canonic.
            wire x_is_nan = (x[30:23] == 8'hFF) && (x[22:0] != 0);
            wire x_abs_ge15 = !x_is_nan && (x[30:0] >= F15[30:0]);
            assign op_y = x_abs_ge15 ? (x[31] ? one_neg : ONE) : t_div;
        end else if (OP == 3) begin : g_recip
            // --- Reciprocal: 1/x ---
            o2v_fp_div #(.EXP(8), .MAN(23)) u_recip (.a(ONE), .b(x), .y(op_y));
        end else if (OP == 4) begin : g_gelu
            // --- Gelu (tanh): 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³))) ---
            localparam [31:0] SQRT_2PI = 32'h3F4C422A;  // √(2/π)
            localparam [31:0] GC       = 32'h3D372713;  // 0.044715
            localparam [31:0] HALF     = 32'h3F000000;  // 0.5
            wire [31:0] g_x2, g_x3, g_cx3, g_sum, g_inner;
            o2v_fp_mul #(.EXP(8), .MAN(23)) g_m0 (.a(x), .b(x), .y(g_x2));
            o2v_fp_mul #(.EXP(8), .MAN(23)) g_m1 (.a(g_x2), .b(x), .y(g_x3));
            o2v_fp_mul #(.EXP(8), .MAN(23)) g_m2 (.a(GC), .b(g_x3), .y(g_cx3));
            o2v_fp_add #(.EXP(8), .MAN(23)) g_a0 (.a(x), .b(g_cx3), .y(g_sum));
            o2v_fp_mul #(.EXP(8), .MAN(23)) g_m3 (.a(SQRT_2PI), .b(g_sum), .y(g_inner));
            // tanh(g_inner): refolosim exact structura tanh pe g_inner.
            wire [31:0] g_2in;
            o2v_fp_mul #(.EXP(8), .MAN(23)) g_m4 (.a(TWO), .b(g_inner), .y(g_2in));
            wire [31:0] g_e2;
            o2v_exp #(.EXP(8), .MAN(23)) g_exp (.x(g_2in), .y(g_e2));
            wire [31:0] g_tnum, g_tden, g_tdiv;
            o2v_fp_add #(.EXP(8), .MAN(23)) g_a1 (.a(g_e2), .b(one_neg), .y(g_tnum));
            o2v_fp_add #(.EXP(8), .MAN(23)) g_a2 (.a(g_e2), .b(ONE), .y(g_tden));
            o2v_fp_div #(.EXP(8), .MAN(23)) g_d0 (.a(g_tnum), .b(g_tden), .y(g_tdiv));
            wire g_in_nan = (g_inner[30:23] == 8'hFF) && (g_inner[22:0] != 0);
            wire g_in_ge15 = !g_in_nan && (g_inner[30:0] >= F15[30:0]);
            wire [31:0] g_tanh = g_in_ge15 ? (g_inner[31] ? one_neg : ONE) : g_tdiv;
            wire [31:0] g_1pt;
            o2v_fp_add #(.EXP(8), .MAN(23)) g_a3 (.a(ONE), .b(g_tanh), .y(g_1pt));
            wire [31:0] g_hx;
            o2v_fp_mul #(.EXP(8), .MAN(23)) g_m5 (.a(HALF), .b(x), .y(g_hx));
            o2v_fp_mul #(.EXP(8), .MAN(23)) g_m6 (.a(g_hx), .b(g_1pt), .y(op_y));
        end else if (OP == 5) begin : g_log
            // --- Log ---
            o2v_log #(.EXP(8),.MAN(23)) u_log (.x(x), .y(op_y));
        end else if (OP == 6) begin : g_sqrt
            // --- Sqrt ---
            o2v_sqrt #(.EXP(8),.MAN(23)) u_sqrt (.x(x), .y(op_y));
        end else if (OP == 7) begin : g_erf
            // --- Erf ---
            o2v_erf #(.EXP(8),.MAN(23)) u_erf (.x(x), .y(op_y));
        end else if (OP == 8) begin : g_sin
            // --- Sin ---
            o2v_sincos #(.EXP(8),.MAN(23),.IS_COS(0)) u_sin (.x(x), .y(op_y));
        end else if (OP == 9) begin : g_cos
            // --- Cos ---
            o2v_sincos #(.EXP(8),.MAN(23),.IS_COS(1)) u_cos (.x(x), .y(op_y));
        end else begin : g_default
            assign op_y = {W{1'b0}};
        end
    endgenerate

    // Toate activările întorc NaN canonic pentru intrare NaN (consistent cu
    // ref-urile). Gardă unică la ieșire (unele căi — sigmoid/gelu — nu propagă
    // NaN canonic prin div/sat). Pentru ±inf, fiecare nucleu tratează separat.
    wire in_is_nan = (x[30:23] == 8'hFF) && (x[22:0] != 0);
    assign out_wdata = in_is_nan ? 32'h7FC00000 : op_y;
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
