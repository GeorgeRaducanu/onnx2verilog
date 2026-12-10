// o2v_quantize_linear — ONNX QuantizeLinear. Verilog-2001.
// Generator onnx2verilog v0.1.
//
// y = saturate( round_half_to_even(x / y_scale) + y_zp )  în domeniul int țintă.
//   x       f32                              = in0
//   y_scale f32 (1-element)                  = in1
//   y_zp    int (1-element, dacă HAS_ZP)     = in2 ; default 0
// Împărțire în f32 (o2v_fp_div, bit-exact), RNE pe câtul real (o2v_fp_to_int_rne),
// adunare zero point pe întreg, saturare la [0,2^OUT_W-1] (unsigned) sau
// [-2^(OUT_W-1), 2^(OUT_W-1)-1] (signed).
//
// Element-wise: y_scale/y_zp citite o dată (fază S_LOAD). RAM sincronă: adresa
// prezentată într-un ciclu, rdata valid în următorul.

module o2v_quantize_linear #(
    parameter EXP     = 8,
    parameter MAN     = 23,
    parameter OUT_W   = 8,
    parameter OUT_SGN = 1,
    parameter HAS_ZP  = 0,
    parameter NUMEL   = 1,
    parameter AW_IN0  = 1,
    parameter AW_IN1  = 1,
    parameter AW_IN2  = 1,
    parameter AW_OUT  = 1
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
    input  wire [OUT_W-1:0]   in2_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [OUT_W-1:0]   out_wdata,
    output wire               out_we
);
    localparam FW = EXP + MAN + 1;
    localparam S_IDLE = 3'd0, S_LOAD = 3'd1, S_LATCH = 3'd2,
               S_ADDR = 3'd3, S_WR   = 3'd4, S_DONE  = 3'd5;
    reg [2:0] state;
    reg [31:0] k;

    reg [FW-1:0]    scale;
    reg [OUT_W-1:0] y_zp;

    assign in1_addr = {AW_IN1{1'b0}};
    assign in2_addr = {AW_IN2{1'b0}};
    assign in0_addr = k[AW_IN0-1:0];
    assign out_addr = k[AW_OUT-1:0];

    // x / scale în f32.
    wire [FW-1:0] quo;
    o2v_fp_div #(.EXP(EXP), .MAN(MAN)) u_div (.a(in0_rdata), .b(scale), .y(quo));

    // RNE la întreg (lățime de lucru 33 biți cu semn).
    localparam QW = 33;
    wire signed [QW-1:0] rint;
    wire rint_ovf, rint_nan;
    o2v_fp_to_int_rne #(.EXP(EXP), .MAN(MAN), .OW(QW)) u_rne (
        .x(quo), .q(rint), .ovf(rint_ovf), .is_nan(rint_nan));

    // + y_zp (zp extins cu semn la lățime de lucru).
    wire signed [QW-1:0] zp_ext = OUT_SGN
        ? {{(QW-OUT_W){y_zp[OUT_W-1]}}, y_zp}
        : {{(QW-OUT_W){1'b0}},          y_zp};
    wire signed [QW-1:0] sum = rint + (HAS_ZP ? zp_ext : {QW{1'b0}});

    // Limitele domeniului de ieșire.
    wire signed [QW-1:0] out_max = OUT_SGN
        ? ((33'sd1 << (OUT_W-1)) - 1)
        : ((33'sd1 << OUT_W) - 1);
    wire signed [QW-1:0] out_min = OUT_SGN
        ? (-(33'sd1 << (OUT_W-1)))
        : (33'sd0);

    // Saturare. La depășire din RNE (valoare uriașă / inf), saturăm pe semn.
    // NaN: comportament ORT -> saturăm la min (rar; modelele evită NaN).
    reg [OUT_W-1:0] y_sat;
    always @(*) begin
        if (rint_nan) begin
            y_sat = out_min[OUT_W-1:0];
        end else if (rint_ovf) begin
            // câtul a depășit intervalul de 33 biți: saturăm pe semnul câtului.
            y_sat = quo[FW-1] ? out_min[OUT_W-1:0] : out_max[OUT_W-1:0];
        end else if (sum > out_max) begin
            y_sat = out_max[OUT_W-1:0];
        end else if (sum < out_min) begin
            y_sat = out_min[OUT_W-1:0];
        end else begin
            y_sat = sum[OUT_W-1:0];
        end
    end

    assign out_wdata = y_sat;
    assign out_we = (state == S_WR);

    wire last = (k == NUMEL-1);
    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0; k <= 0;
            scale <= 0; y_zp <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    k <= 0; scale <= 0; y_zp <= 0;
                    state <= S_LOAD;
                end
                S_LOAD: state <= S_LATCH;
                S_LATCH: begin
                    scale <= in1_rdata;
                    if (HAS_ZP) y_zp <= in2_rdata;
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
