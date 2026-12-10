// o2v_cast_fp_int — Cast între float (parametric EXP/MAN) și întreg (i8..i64).
// Verilog-2001. Generator onnx2verilog v0.1.
//
// DIR=0: float -> int. Trunchiere spre zero, saturare la domeniul tipului țintă
//        (NaN -> 0), identic cu semantica `as` din Rust folosită în `ref`.
// DIR=1: int -> float. RNE (round to nearest, ties to even).
//
// Float parametric: FW = EXP+MAN+1 biți. sign=bit[FW-1], exp=bits[FW-2:MAN],
// mantisă=bits[MAN-1:0], bias=(1<<(EXP-1))-1, exp "tot 1" = (1<<EXP)-1.
// Valorile implicite EXP=8, MAN=23 reproduc EXACT vechiul comportament f32.
//
// INT_W = lățimea întregului (<=64), INT_SGN = 1 dacă signed. Magnitudinea de
// lucru este pe 64 de biți. W_IN/W_OUT = lățimile magistralelor de memorie.

module o2v_cast_fp_int #(
    parameter EXP     = 8,
    parameter MAN     = 23,
    parameter DIR     = 0,
    parameter INT_W   = 32,
    parameter INT_SGN = 1,
    parameter W_IN    = 32,
    parameter W_OUT   = 32,
    parameter NUMEL   = 1,
    parameter AW_IN0  = 1,
    parameter AW_OUT  = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    output wire [AW_IN0-1:0]  in0_addr,
    input  wire [W_IN-1:0]    in0_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [W_OUT-1:0]   out_wdata,
    output wire               out_we
);
    // ---- Latimi derivate din parametri (literali/aritmetica, fara $clog2) ----
    localparam FW   = EXP + MAN + 1;        // latime cuvant float
    localparam SIG  = MAN + 1;              // mantisa cu bit implicit
    localparam BIAS = (1 << (EXP-1)) - 1;   // bias exponent
    localparam EALL = (1 << EXP) - 1;       // exponent "tot 1" (inf/nan)

    localparam S_IDLE = 2'd0, S_ADDR = 2'd1, S_WR = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;
    reg [31:0] k;

    assign in0_addr = k[AW_IN0-1:0];
    assign out_addr = k[AW_OUT-1:0];

    // ---------- float -> int ----------
    wire [FW-1:0] fbits = in0_rdata[FW-1:0];
    wire          f_s   = fbits[FW-1];
    wire [EXP-1:0] f_e  = fbits[FW-2:MAN];
    wire [MAN-1:0] f_m  = fbits[MAN-1:0];
    wire f_e_zero = (f_e == {EXP{1'b0}});
    wire f_e_max  = (f_e == EALL[EXP-1:0]);
    wire f_m_zero = (f_m == {MAN{1'b0}});
    wire f_is_nan = f_e_max && !f_m_zero;
    wire f_is_inf = f_e_max && f_m_zero;

    // Mantisă cu bit implicit (1.m) pentru normale. Subnormale => |x|<1 => 0.
    // Latime SIG biti; o extindem la 64 la deplasare.
    wire [SIG-1:0] f_sig = {1'b1, f_m};
    // Exponent nepolarizat (cu semn, latime generoasa).
    // f_exp = (valoarea campului exp) - BIAS. Latime EXP+2 ajunge.
    localparam EEW = EXP + 2;
    wire signed [EEW-1:0] f_exp =
        $signed({2'b0, f_e}) - $signed(BIAS[EEW-1:0]);

    // |x| = f_sig * 2^(f_exp - MAN). Intreg trunchiat = f_sig deplasat cu
    // (f_exp - MAN). Magnitudinea pe 64 de biti.
    reg [63:0] mag;
    reg mag_ovf;                      // magnitudine >= 2^64 (depaseste orice INT_W<=64)
    integer sh;
    always @(*) begin
        mag_ovf = 1'b0;
        if (f_e_zero) begin
            mag = 64'd0;                 // subnormal sau zero => |x|<1 => 0
        end else if (f_exp < 0) begin
            mag = 64'd0;                 // |x| < 1 => 0
        end else if (f_exp >= 64) begin
            // magnitudinea are > 64 biti => depaseste orice domeniu intreg
            mag = 64'hFFFFFFFFFFFFFFFF;
            mag_ovf = 1'b1;
        end else if (f_exp >= MAN) begin
            sh = f_exp - MAN;
            if (sh >= 64) begin mag = 64'hFFFFFFFFFFFFFFFF; mag_ovf = 1'b1; end
            else mag = ({{(64-SIG){1'b0}}, f_sig}) << sh;
        end else begin
            sh = MAN - f_exp;
            mag = ({{(64-SIG){1'b0}}, f_sig}) >> sh;  // trunchiere spre zero
        end
    end

    // Saturare la domeniul tipului țintă (semantica Rust `as`).
    reg [W_OUT-1:0] int_out;
    wire [63:0] smax = INT_SGN ? ((64'd1 << (INT_W-1)) - 1)
                               : ((INT_W==64) ? 64'hFFFFFFFFFFFFFFFF
                                              : ((64'd1 << INT_W) - 1));
    wire [63:0] smin_mag = INT_SGN ? (64'd1 << (INT_W-1)) : 64'd0; // |INT_MIN|
    always @(*) begin
        if (f_is_nan) begin
            int_out = {W_OUT{1'b0}};                 // NaN -> 0
        end else if (!f_s) begin
            // pozitiv: saturare la max
            if (f_is_inf || mag_ovf || mag > smax) int_out = smax[W_OUT-1:0];
            else int_out = mag[W_OUT-1:0];
        end else begin
            // negativ
            if (INT_SGN) begin
                if (f_is_inf || mag_ovf || mag > smin_mag) int_out = (~smin_mag[W_OUT-1:0]) + 1'b1; // INT_MIN
                else int_out = (~mag[W_OUT-1:0]) + 1'b1; // -mag în complement
            end else begin
                int_out = {W_OUT{1'b0}}; // negativ -> 0 pentru unsigned
            end
        end
    end

    // ---------- int -> float ----------
    wire [INT_W-1:0] ival = in0_rdata[INT_W-1:0];
    wire i_neg = INT_SGN && ival[INT_W-1];
    // magnitudinea pe INT_W biți (negare in complement la latimea intregului),
    // apoi extindere cu zero la 64.
    wire [INT_W-1:0] imag = i_neg ? ((~ival) + 1'b1) : ival;
    wire [63:0] iabs = {{(64-INT_W){1'b0}}, imag};

    // Normalizare: gaseste MSB, construieste mantisa SIG biti + RNE.
    integer bi;
    reg [6:0] msb;      // poziția MSB (0..63)
    reg found;
    reg [63:0] m64;
    reg [MAN-1:0] frac;
    reg g, rb, st;
    reg signed [EEW:0] exp_f;    // exponent stocat provizoriu (cu semn)
    reg [FW-1:0] f_out;
    reg roundup;
    reg [SIG:0] frac_inc;        // SIG+1 biti pentru carry de rotunjire
    always @(*) begin
        if (iabs == 0) begin
            f_out = {FW{1'b0}};  // +0.0
        end else begin
            // MSB.
            msb = 0; found = 1'b0;
            for (bi = 63; bi >= 0; bi = bi - 1) begin
                if (!found && iabs[bi]) begin msb = bi[6:0]; found = 1'b1; end
            end
            // valoare = iabs, exponent nebiasat = msb.
            exp_f = $signed({3'b0, msb}) + $signed(BIAS[EEW:0]);
            // aliniere: aducem MSB pe poziția 63.
            m64 = iabs << (63 - msb);
            // bitul implicit = m64[63]; fractia = urmatorii MAN biti.
            // frac = m64[62 : 63-MAN]; guard = m64[62-MAN]; restul => sticky.
            frac = m64[62 -: MAN];
            g    = (63-MAN-1 >= 0) ? m64[62-MAN] : 1'b0;
            rb   = (63-MAN-2 >= 0) ? m64[61-MAN] : 1'b0;
            // sticky = OR a tot ce e sub guard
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
                // carry: mantisa 0, exponent +1.
                if ((exp_f + 1) >= $signed(EALL[EEW:0]))
                    f_out = {i_neg, {EXP{1'b1}}, {MAN{1'b0}}};   // overflow -> inf
                else
                    f_out = {i_neg, (exp_f[EXP-1:0] + 1'b1), {MAN{1'b0}}};
            end else begin
                if (exp_f >= $signed(EALL[EEW:0]))
                    f_out = {i_neg, {EXP{1'b1}}, {MAN{1'b0}}};   // overflow -> inf
                else
                    f_out = {i_neg, exp_f[EXP-1:0], frac_inc[MAN-1:0]};
            end
        end
    end

    reg [W_OUT-1:0] result;
    always @(*) begin
        if (DIR == 0) result = int_out;
        else          result = f_out;   // zero-extins la W_OUT (W_OUT >= FW)
    end
    assign out_wdata = result;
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
