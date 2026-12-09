// o2v_cast_fp_int — Cast între f32 și întreg (i32/i64). Verilog-2001.
// Generator onnx2verilog v0.1.
//
// DIR=0: f32 -> int. Trunchiere spre zero, saturare la domeniul tipului țintă
//        (NaN -> 0), identic cu semantica `as` din Rust folosită în `ref`.
// DIR=1: int -> f32. RNE (round to nearest, ties to even).
//
// INT_W = lățimea întregului (32 sau 64), INT_SGN = 1 dacă signed.
// Lățimea magistralei W = max(32, INT_W): f32 ocupă 32 de biți jos; întregul
// ocupă INT_W biți. Emitterul potrivește lățimile memoriilor (f32=32, i64=64).

module o2v_cast_fp_int #(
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
    localparam S_IDLE = 2'd0, S_ADDR = 2'd1, S_WR = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;
    reg [31:0] k;

    assign in0_addr = k[AW_IN0-1:0];
    assign out_addr = k[AW_OUT-1:0];

    // ---------- f32 -> int ----------
    wire [31:0] fbits = in0_rdata[31:0];
    wire        f_s   = fbits[31];
    wire [7:0]  f_e   = fbits[30:23];
    wire [22:0] f_m   = fbits[22:0];
    wire f_is_nan = (f_e == 8'hFF) && (f_m != 0);
    wire f_is_inf = (f_e == 8'hFF) && (f_m == 0);

    // Mantisă cu bit implicit (1.m) pentru normale; subnormale => |valoare|<1 => 0.
    wire [23:0] f_sig = {1'b1, f_m};
    // Exponent nepolarizat.
    wire signed [9:0] f_exp = $signed({2'b0, f_e}) - 127;

    // Valoarea trunchiată spre zero, pe 64 de biți fără semn (magnitudinea).
    // |x| = f_sig * 2^(f_exp-23). Întreg = f_sig deplasat cu (f_exp-23).
    reg [63:0] mag;
    integer sh;
    always @(*) begin
        if (f_e == 0) begin
            mag = 64'd0;                 // subnormal sau zero => |x|<1 => trunchiat 0
        end else if (f_exp < 0) begin
            mag = 64'd0;                 // |x| < 1 => 0
        end else if (f_exp >= 23) begin
            sh = f_exp - 23;
            if (sh >= 64) mag = 64'hFFFFFFFFFFFFFFFF; // va fi saturat oricum
            else mag = {40'd0, f_sig} << sh;
        end else begin
            sh = 23 - f_exp;
            mag = {40'd0, f_sig} >> sh;  // trunchiere spre zero
        end
    end

    // Saturare la domeniul tipului țintă (semantica Rust `as`).
    reg [W_OUT-1:0] int_out;
    // Limite pe INT_W.
    wire [63:0] smax = INT_SGN ? ((64'd1 << (INT_W-1)) - 1) : ((INT_W==64) ? 64'hFFFFFFFFFFFFFFFF : ((64'd1 << INT_W) - 1));
    wire [63:0] smin_mag = INT_SGN ? (64'd1 << (INT_W-1)) : 64'd0; // magnitudinea lui INT_MIN
    always @(*) begin
        if (f_is_nan) begin
            int_out = {W_OUT{1'b0}};                 // NaN -> 0
        end else if (!f_s) begin
            // pozitiv: saturare la max
            if (f_is_inf || mag > smax) int_out = smax[W_OUT-1:0];
            else int_out = mag[W_OUT-1:0];
        end else begin
            // negativ
            if (INT_SGN) begin
                if (f_is_inf || mag > smin_mag) int_out = (~smin_mag[W_OUT-1:0]) + 1'b1; // INT_MIN
                else int_out = (~mag[W_OUT-1:0]) + 1'b1; // -mag în complement față de 2
            end else begin
                int_out = {W_OUT{1'b0}}; // negativ -> 0 pentru unsigned
            end
        end
    end

    // ---------- int -> f32 ----------
    // Valoarea de intrare pe INT_W biți.
    wire [INT_W-1:0] ival = in0_rdata[INT_W-1:0];
    wire i_neg = INT_SGN && ival[INT_W-1];
    // magnitudinea pe INT_W biți (negare în complement față de 2 la lățimea
    // întregului), apoi extindere cu zero la 64 — altfel negarea unui întreg
    // zero-extins la 64 ar seta biții de sus și ar strica magnitudinea.
    wire [INT_W-1:0] imag = i_neg ? ((~ival) + 1'b1) : ival;
    wire [63:0] iabs = {{(64-INT_W){1'b0}}, imag};

    // Normalizare: găsește MSB, construiește mantisă + RNE.
    integer bi;
    reg [6:0] msb;      // poziția MSB (0..63)
    reg found;
    reg [63:0] m64;
    reg [22:0] frac;
    reg g, rb, st;
    reg [7:0] exp_f;
    reg [31:0] f_out;
    reg roundup;
    reg [23:0] frac_inc;
    always @(*) begin
        if (iabs == 0) begin
            f_out = 32'd0;  // +0.0
        end else begin
            // MSB.
            msb = 0; found = 1'b0;
            for (bi = 63; bi >= 0; bi = bi - 1) begin
                if (!found && iabs[bi]) begin msb = bi[6:0]; found = 1'b1; end
            end
            // valoare = iabs, exponent = msb.
            exp_f = msb + 127;
            // aliniere: aducem MSB pe poziția 63.
            m64 = iabs << (63 - msb);
            // bitul implicit = m64[63]; fracția = următorii 23 biți.
            frac = m64[62:40];
            g    = m64[39];
            rb   = m64[38];
            st   = |m64[37:0];
            roundup = g && (rb || st || frac[0]);
            frac_inc = {1'b0, frac} + (roundup ? 1'b1 : 1'b0);
            if (frac_inc[23]) begin
                // carry: mantisă 0, exponent +1.
                f_out = {i_neg, exp_f + 8'd1, 23'd0};
            end else begin
                f_out = {i_neg, exp_f, frac_inc[22:0]};
            end
        end
    end

    reg [W_OUT-1:0] result;
    always @(*) begin
        if (DIR == 0) result = int_out;
        else          result = f_out[W_OUT-1:0];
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
