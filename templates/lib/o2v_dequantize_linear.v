// o2v_dequantize_linear — ONNX DequantizeLinear. Verilog-2001.
// Generator onnx2verilog v0.1.
//
// y(f32) = (f32(x) - f32(x_zp)) * x_scale
//   x       int (IN_W biți, semn IN_SGN)      = in0
//   x_scale f32 (1-element)                   = in1
//   x_zp    int (1-element, dacă HAS_ZP)      = in2 ; default 0
//
// f32(x) și f32(x_zp) via conversia int->f32 RNE (o2v_int_to_fp). Scădere în f32
// prin o2v_fp_add cu bitul de semn al scăzătorului inversat. Înmulțire f32 prin
// o2v_fp_mul. Ieșire f32 (EXP=8, MAN=23).
//
// Element-wise: un singur x pe pas; x_scale și x_zp citite o dată (fază S_LOAD).
// RAM sincronă: adresa prezentată într-un ciclu, rdata valid în următorul.

module o2v_dequantize_linear #(
    parameter EXP    = 8,
    parameter MAN    = 23,
    parameter IN_W   = 8,
    parameter IN_SGN = 1,
    parameter HAS_ZP = 0,
    parameter NUMEL  = 1,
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
    input  wire [IN_W-1:0]    in0_rdata,
    output wire [AW_IN1-1:0]  in1_addr,
    input  wire [EXP+MAN:0]   in1_rdata,
    output wire [AW_IN2-1:0]  in2_addr,
    input  wire [IN_W-1:0]    in2_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [EXP+MAN:0]   out_wdata,
    output wire               out_we
);
    localparam FW = EXP + MAN + 1;
    localparam S_IDLE = 3'd0, S_LOAD = 3'd1, S_LATCH = 3'd2,
               S_ADDR = 3'd3, S_WR   = 3'd4, S_DONE  = 3'd5;
    reg [2:0] state;
    reg [31:0] k;

    // scale și zp latch-uite în faza de init.
    reg [FW-1:0]   scale;
    reg [IN_W-1:0] x_zp;

    assign in1_addr = {AW_IN1{1'b0}};
    assign in2_addr = {AW_IN2{1'b0}};
    assign in0_addr = k[AW_IN0-1:0];
    assign out_addr = k[AW_OUT-1:0];

    // f32(x) și f32(x_zp).
    wire [FW-1:0] fx, fzp;
    o2v_int_to_fp #(.EXP(EXP), .MAN(MAN), .IN_W(IN_W), .IN_SGN(IN_SGN))
        u_cx  (.x(in0_rdata), .y(fx));
    o2v_int_to_fp #(.EXP(EXP), .MAN(MAN), .IN_W(IN_W), .IN_SGN(IN_SGN))
        u_czp (.x(x_zp), .y(fzp));

    // (f32(x) - f32(x_zp)) : adunare cu semnul lui fzp inversat.
    wire [FW-1:0] fzp_neg = {~fzp[FW-1], fzp[FW-2:0]};
    wire [FW-1:0] diff;
    o2v_fp_add #(.EXP(EXP), .MAN(MAN)) u_sub (.a(fx), .b(fzp_neg), .y(diff));

    // diff * scale.
    wire [FW-1:0] prod;
    o2v_fp_mul #(.EXP(EXP), .MAN(MAN)) u_mul (.a(diff), .b(scale), .y(prod));

    assign out_wdata = prod;
    assign out_we = (state == S_WR);

    wire last = (k == NUMEL-1);
    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0; k <= 0;
            scale <= 0; x_zp <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    k <= 0; scale <= 0; x_zp <= 0;
                    state <= S_LOAD;     // prezintă adresa 0 pe in1/in2
                end
                S_LOAD: state <= S_LATCH;
                S_LATCH: begin
                    scale <= in1_rdata;
                    if (HAS_ZP) x_zp <= in2_rdata;
                    state <= S_ADDR;
                end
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
