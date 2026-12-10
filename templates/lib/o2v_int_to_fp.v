// o2v_int_to_fp — conversie întreg (lățime IN_W<=64, semn IN_SGN) -> float
// parametric (EXP,MAN) cu RNE. Pur combinațional. Verilog-2001.
// Generator onnx2verilog v0.1.
//
// Logica RNE int->float este extrasă din o2v_cast_fp_int (DIR=1): găsim MSB-ul
// magnitudinii, construim mantisa SIG=MAN+1 biți + guard/round/sticky, rotunjim
// ties-to-even, tratăm carry-ul de rotunjire și overflow->inf.
// Pentru valorile uzuale (int8/uint8, int32) conversia este exactă.

module o2v_int_to_fp #(
    parameter EXP    = 8,
    parameter MAN    = 23,
    parameter IN_W   = 32,
    parameter IN_SGN = 1
) (
    input  wire [IN_W-1:0]   x,
    output wire [EXP+MAN:0]  y
);
    localparam FW   = EXP + MAN + 1;
    localparam SIG  = MAN + 1;
    localparam BIAS = (1 << (EXP-1)) - 1;
    localparam EALL = (1 << EXP) - 1;
    localparam EEW  = EXP + 2;

    wire i_neg = IN_SGN && x[IN_W-1];
    wire [IN_W-1:0] imag = i_neg ? ((~x) + 1'b1) : x;
    wire [63:0] iabs = {{(64-IN_W){1'b0}}, imag};

    integer bi;
    reg [6:0] msb;
    reg found;
    reg [63:0] m64;
    reg [MAN-1:0] frac;
    reg g, rb, st;
    reg signed [EEW:0] exp_f;
    reg [FW-1:0] f_out;
    reg roundup;
    reg [SIG:0] frac_inc;
    always @(*) begin
        if (iabs == 0) begin
            f_out = {FW{1'b0}};  // +0.0
        end else begin
            msb = 0; found = 1'b0;
            for (bi = 63; bi >= 0; bi = bi - 1) begin
                if (!found && iabs[bi]) begin msb = bi[6:0]; found = 1'b1; end
            end
            exp_f = $signed({3'b0, msb}) + $signed(BIAS[EEW:0]);
            m64 = iabs << (63 - msb);
            frac = m64[62 -: MAN];
            g    = (63-MAN-1 >= 0) ? m64[62-MAN] : 1'b0;
            rb   = (63-MAN-2 >= 0) ? m64[61-MAN] : 1'b0;
            begin : sticky_i2f
                integer q;
                st = rb;
                for (q = 0; q < 64; q = q + 1) begin
                    if (q < (62-MAN-1)) st = st | m64[q];
                end
            end
            roundup = g && (st || frac[0]);
            frac_inc = {1'b0, 1'b1, frac} + (roundup ? 1'b1 : 1'b0);
            if (frac_inc[SIG]) begin
                if ((exp_f + 1) >= $signed(EALL[EEW:0]))
                    f_out = {i_neg, {EXP{1'b1}}, {MAN{1'b0}}};
                else
                    f_out = {i_neg, (exp_f[EXP-1:0] + 1'b1), {MAN{1'b0}}};
            end else begin
                if (exp_f >= $signed(EALL[EEW:0]))
                    f_out = {i_neg, {EXP{1'b1}}, {MAN{1'b0}}};
                else
                    f_out = {i_neg, exp_f[EXP-1:0], frac_inc[MAN-1:0]};
            end
        end
    end

    assign y = f_out;
endmodule
